"""Intra-task acceptance rates: how often a node of the intra-task speculation tree is accepted.

For every response of the offline trajectories and every prefix of it, the candidate tree is
built exactly as the EchoTree drafter builds it at inference time
(``echotree.drafter.kernels.build_pool`` over ``echotree.drafter.memory.MemoryIndex``): the
candidates are the earlier occurrences of the prefix's last token, in the earlier responses of the
same episode and earlier in the response itself, and their continuations form a tree. A node is
accepted when its token path equals the recorded continuation of the response. Every node is
counted in the bin of its features (``echotree.drafter.bins.node_bin``): tree depth, match length,
number of candidates sharing the node, number of candidates, candidate rank and candidate source.

The file ``acceptance-rates.npz`` stores these (rejected, accepted) counts per bin.
``echotree.drafter.prior.load_static_table`` reads it and turns the counts into acceptance rates
by depth and match length, refined with the other match features and smoothed toward the coarser
groups where counts are sparse (``echotree.drafter.prior.smooth_counts``).
"""
from __future__ import annotations

import contextlib
import json
import multiprocessing
from collections.abc import Iterable
from pathlib import Path

import numba
import numpy as np

from echotree.drafter import bins as B
from echotree.drafter import kernels as K
from echotree.drafter import prior as drafter_prior
from echotree.drafter.memory import MemoryIndex

from .trajectories import Response, file_sha256, group_episodes

ACCEPTANCE_FILE = "acceptance-rates.npz"
POOL = K.POOL_SIZE            # candidates per prefix
KPF = K.MAX_CONTINUATION      # continuation tokens per candidate
BLOCK = 40                    # responses per worker task


@numba.njit(cache=True)
def candidate_rows(y, mem, index_tokens, index_positions, mem_category):
    """Candidates of one response ``y``: one row per prefix y[:p] (p >= 1) that has any.

    Row fields: the number of candidates k and, per candidate i < k, its backward match length L,
    continuation length AV, source category, agreement F with the recorded continuation y[p:]
    (at most 64 tokens), and the common-prefix lengths M[i, j] with the other continuations
    (M[i, i] = AV[i]).
    """
    max_rows = max(0, len(y) - 1)
    sizes = np.empty(max_rows, np.uint8)
    L = np.zeros((max_rows, POOL), np.uint8)
    F = np.zeros((max_rows, POOL), np.uint8)
    AV = np.zeros((max_rows, POOL), np.uint8)
    cat = np.full((max_rows, POOL), 255, np.uint8)
    M = np.zeros((max_rows, POOL, POOL), np.uint8)
    C = np.empty((POOL, KPF), np.int64)     # the candidates of one prefix: continuation tokens,
    length = np.zeros(POOL, np.int64)       # continuation lengths,
    match = np.zeros(POOL, np.int64)        # backward match lengths
    source = np.zeros(POOL, np.int64)       # and source categories
    nrow = 0
    for p in range(1, len(y)):
        k = K.build_pool(y[:p], mem, index_tokens, index_positions, mem_category, C, length, match, source)
        if k == 0:
            continue
        sizes[nrow] = k
        limit = min(KPF, len(y) - p)
        for i in range(k):
            L[nrow, i], AV[nrow, i], cat[nrow, i] = match[i], length[i], source[i]
            f = 0
            while f < min(limit, length[i]) and C[i, f] == y[p + f]:
                f += 1
            F[nrow, i] = f
            M[nrow, i, i] = length[i]
            for j in range(i):
                t = 0
                while t < min(length[i], length[j]) and C[i, t] == C[j, t]:
                    t += 1
                M[nrow, i, j] = t
                M[nrow, j, i] = t
        nrow += 1
    return sizes[:nrow], L[:nrow], F[:nrow], AV[:nrow], cat[:nrow], M[:nrow]


@numba.njit(cache=True)
def count_rows(sizes, L, F, AV, cat, M, counts):
    """Add the (rejected, accepted) node counts of these rows to counts[NBIN, 2].

    The nodes of a row are the tree of its k continuations. Candidate i owns depths gi+1 .. AV[i],
    where gi is its longest common prefix with a better-ranked candidate; the node at depth t is
    shared by the candidates j with M[i, j] >= t, and it is accepted iff F[i] >= t.
    """
    hv = np.zeros(KPF + 2, np.int64)
    cge = np.zeros(KPF + 2, np.int64)
    for r in range(len(sizes)):
        k = int(sizes[r])
        for i in range(k):
            gi = 0
            for j in range(i):
                if M[r, i, j] > gi:
                    gi = M[r, i, j]
            av = int(AV[r, i])
            if av <= gi:
                continue
            hv[:] = 0
            for j in range(k):
                v = int(M[r, i, j])
                if v > KPF:
                    v = KPF
                hv[v] += 1
            cum = 0
            for v in range(KPF, -1, -1):
                cum += hv[v]
                cge[v] = cum
            Li, Fi, ci = int(L[r, i]), int(F[r, i]), int(cat[r, i])
            for t in range(gi + 1, av + 1):
                b = B.node_bin(t, Li, cge[t], k, i, ci)
                counts[b, 1 if Fi >= t else 0] += 1


def _count_response(episode, index: int, counts: np.ndarray) -> int:
    """Add the node counts of response ``index`` of an episode, whose history is the responses before it.

    Returns its number of prefixes with candidates.
    """
    memory = MemoryIndex.from_replies(episode[:index])
    rows = candidate_rows(np.asarray(episode[index], np.int64), memory.tokens, memory.index_tokens,
                          memory.index_positions, memory.categories)
    count_rows(*rows, counts)
    return len(rows[0])


# One job per response: (token ids of its episode's responses, its index among them). The list is
# set before the worker processes are forked, which share it without copying.
_JOBS: list[tuple[list[tuple[int, ...]], int]] = []


def _count_block(block: tuple[int, int]) -> tuple[np.ndarray, int]:
    counts = np.zeros((B.NBIN, 2), np.int64)
    prefixes = sum(_count_response(episode, index, counts) for episode, index in _JOBS[block[0]:block[1]])
    return counts, prefixes


def count_nodes(responses: Iterable[Response], *, workers: int = 1) -> tuple[np.ndarray, int]:
    """Node counts over all responses: (int64 counts[NBIN, 2], number of prefixes with candidates).

    ``workers`` > 1 counts in that many forked processes; the counts are the same.
    """
    global _JOBS
    jobs = []
    for episode in group_episodes(responses).values():
        tokens = [response.tokens for response in episode]
        jobs.extend((tokens, index) for index in range(len(tokens)))
    blocks = [(first, min(first + BLOCK, len(jobs))) for first in range(0, len(jobs), BLOCK)]
    counts, prefixes = np.zeros((B.NBIN, 2), np.int64), 0
    _JOBS = jobs
    try:
        with contextlib.ExitStack() as stack:
            if workers > 1:
                _count_response([(0,)], 0, np.zeros((B.NBIN, 2), np.int64))    # compile the kernels before the fork
                pool = stack.enter_context(multiprocessing.get_context("fork").Pool(workers))
                parts = pool.imap_unordered(_count_block, blocks)
            else:
                parts = map(_count_block, blocks)
            for part, n in parts:
                counts += part
                prefixes += n
    finally:
        _JOBS = []
    return counts, prefixes


def save_acceptance(path, counts: np.ndarray, metadata: dict) -> None:
    """Write the counts in the format ``echotree.drafter.prior.load_static_table`` reads.

    ``metadata`` must hold ``tokenizer_id``, which ends with the tokenizer digest the drafter checks.
    The bytes depend only on the content, so equal inputs give equal files.
    """
    counts = np.asarray(counts)
    if counts.dtype != np.int64 or counts.shape != (B.NBIN, 2) or np.any(counts < 0) or not np.any(counts):
        raise ValueError("counts must be nonnegative, nonzero int64 [NBIN, 2]")
    if not str(metadata.get("tokenizer_id", "")):
        raise ValueError("metadata requires tokenizer_id")
    with Path(path).open("wb") as file:
        np.savez_compressed(file, counts=counts, schema_version=np.array(drafter_prior.SCHEMA_VERSION),
                            bin_schema_sha256=np.array(B.BIN_SCHEMA_SHA256),
                            metadata_json=np.array(json.dumps(metadata, sort_keys=True)))


def build_acceptance(responses: Iterable[Response], path, *, tokenizer_sha256: str, workers: int = 1) -> dict:
    """Count the nodes of all responses, write ``path`` and check that the drafter's loader accepts it.

    Returns a summary with the file's SHA-256 and ``table_sha256``, the digest of the smoothed
    acceptance rates that a drafter configuration pins.
    """
    responses = list(responses)
    counts, prefixes = count_nodes(responses, workers=workers)
    if not counts.any():
        raise ValueError("no candidate nodes: no response repeats a token of its history or of itself")
    metadata = {"tokenizer_id": f"sha256:{tokenizer_sha256}",
                "tasks": sorted({r.task for r in responses}),
                "episodes": len({(r.task, r.run) for r in responses}),
                "responses": len(responses),
                "tokens": sum(len(r.tokens) for r in responses),
                "prefixes": prefixes,
                "nodes": int(counts.sum())}
    save_acceptance(path, counts, metadata)
    sha256 = file_sha256(path)
    table_sha256 = drafter_prior.table_sha256(drafter_prior.smooth_counts(counts))
    drafter_prior.load_static_table(path, sha256=sha256, table_sha256_expected=table_sha256,
                                    tokenizer_sha256=tokenizer_sha256)
    return {"file": str(path), "sha256": sha256, "table_sha256": table_sha256,
            "tasks": len(metadata["tasks"]), "episodes": metadata["episodes"], "responses": metadata["responses"],
            "tokens": metadata["tokens"], "prefixes": prefixes, "nodes": metadata["nodes"],
            "accepted_nodes": int(counts[:, 1].sum())}
