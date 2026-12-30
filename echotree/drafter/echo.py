"""Drafting from intra-task history: retrieval from the episode's earlier responses and the current response.

The anchor is the last committed token. ``build_candidate_pool`` collects up to 64 continuations that followed
earlier occurrences of the anchor, ranked by match length (how many tokens before the occurrence equal the
tokens before the anchor, at most 32). The continuations form a prefix tree rooted at the anchor:

* ``echo_tree`` keeps the 15 nodes most likely to be accepted according to the acceptance table (best-first
  selection): the intra-task candidate tree;
* ``echo_chain`` picks one continuation and a length with the pass costs: the shorter chain draft that is used
  near the output or context limit.

The identifiers call this retrieval "echo".
"""
from dataclasses import dataclass

import numpy as np

from .kernels import MAX_CONTINUATION, POOL_SIZE, build_pool, chain_select, pair_lcp, select_tree
from .tree import make_tree_spec


@dataclass(frozen=True)
class CandidatePool:
    """The candidate continuations of the anchor, best first (row index = rank in the pool)."""
    tokens: np.ndarray        # (size, 64) int64; row r is valid up to available[r]
    available: np.ndarray     # (size,) int64: continuation length of each candidate (<= 64)
    match_length: np.ndarray  # (size,) int64: match length with the committed prefix (<= 32)
    category: np.ndarray      # (size,) int64: 2 = from an earlier response, 3 = from the current response

    @property
    def size(self):
        return len(self.available)


def build_candidate_pool(prefix, memory):
    """Candidate pool for a nonempty committed prefix and the call's ``MemoryIndex`` (rank = row index)."""
    y = np.asarray(prefix, dtype=np.int64)
    if not len(y) or (y < 0).any():
        raise ValueError("drafting requires a nonempty committed token prefix")
    C = np.zeros((POOL_SIZE, MAX_CONTINUATION), np.int64)
    AV = np.zeros(POOL_SIZE, np.int64)
    L = np.zeros(POOL_SIZE, np.int64)
    cat = np.full(POOL_SIZE, -1, np.int64)
    n = build_pool(y, memory.tokens, memory.index_tokens, memory.index_positions,
                   memory.categories, C, AV, L, cat)
    return CandidatePool(C[:n].copy(), AV[:n].copy(), L[:n].copy(), cat[:n].copy())


def echo_tree(pool, root, table, budget=15, dummy_token=0):
    """The intra-task candidate tree: a best-first selection of at most ``budget`` nodes of the pool's prefix
    tree, as a ``TreeSpec`` rooted at ``root`` and padded to ``budget + 1`` rows; None if no node is selected."""
    if not pool.size:
        return None
    tok = np.empty(budget, np.int64)
    par = np.empty(budget, np.int64)
    dep = np.empty(budget, np.int64)
    n = select_tree(pool.tokens, pool.available, pool.match_length, pool.category,
                    pool.size, table, budget, tok, par, dep)
    if n == 0:
        return None
    return make_tree_spec(int(root), tok[:n], par[:n], dep[:n], pad_to=budget + 1, dummy_token=dummy_token)


def echo_chain(pool, table, base_cost, accept_cost, cap):
    """The retrieval chain: one continuation of the pool cut to 1..cap tokens, chosen with the pass costs, or
    None (no draft)."""
    if not pool.size:
        return None
    lcp = pair_lcp(pool.tokens, pool.available, pool.size)
    owner, depth = chain_select(pool.size, pool.match_length, pool.available, lcp, pool.category,
                                table, base_cost, accept_cost, cap)
    if owner < 0:
        return None
    return tuple(int(t) for t in pool.tokens[owner, :depth])
