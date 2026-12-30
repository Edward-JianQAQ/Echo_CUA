"""The acceptance table: the acceptance rates of intra-task candidate nodes, per bin.

The acceptance-table file (``artifacts.acceptance_rates`` of the drafter configuration, a ``.npz``) holds node
acceptance counts per bin (``bins.py``), measured offline on the model's own trajectories on other tasks:
``counts[b] = (rejected, accepted)`` candidate nodes of bin b. ``smooth_counts`` turns the counts into acceptance
probabilities with three-level hierarchical shrinkage (m = ``bins.M_SHRINK`` = 20)::

    overall rate -> (depth, match) -> (depth, match, members, pool) -> all features

The estimate of each level is (accepted + m * estimate of the level before it) / (nodes + m). The table does not
change once it is loaded: ``load_static_table`` returns it read-only.

Fields of the file: ``schema_version`` (1), ``bin_schema_sha256`` (must equal ``bins.BIN_SCHEMA_SHA256``),
``metadata_json`` (its ``tokenizer_id`` names the tokenizer the counts were taken with) and ``counts`` (integers,
shape [NBIN, 2]). The table hash of the configuration (``table_sha256``) covers the smoothed float64 values bit
for bit, so ``smooth_counts`` must keep its order of NumPy operations.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import bins

SCHEMA_VERSION = 1


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def smooth_counts(counts):
    """Acceptance probability per bin (float64[NBIN]) from integer counts[NBIN, 2] = (rejected, accepted).

    The total count must stay below 2**53, so that every float64 sum of counts is exact.
    """
    counts = np.asarray(counts)
    if counts.dtype.kind not in "iu" or counts.shape != (bins.NBIN, 2) or np.any(counts < 0):
        raise ValueError("counts must be nonnegative integers of shape (NBIN, 2)")
    if np.sum(counts, dtype=np.float64) >= 2**53:
        raise ValueError("total node counts exceed exact float64 integer precision")
    c = counts.astype(np.int64, copy=False).astype(np.float64)
    n, pos = (c[:, 0] + c[:, 1], c[:, 1])
    global_probability = pos.sum() / max(n.sum(), 1.0)
    shape = (bins.NT, bins.NL, bins.NC, bins.NK, bins.NR, bins.NCAT)
    nC, pC = (n.reshape(shape), pos.reshape(shape))
    nA, pA = (nC.sum((2, 3, 4, 5)), pC.sum((2, 3, 4, 5)))
    PA = (pA + bins.M_SHRINK * global_probability) / (nA + bins.M_SHRINK)
    nB, pB = (nC.sum((4, 5)), pC.sum((4, 5)))
    PB = (pB + bins.M_SHRINK * PA[:, :, None, None]) / (nB + bins.M_SHRINK)
    PC = (pC + bins.M_SHRINK * PB[:, :, :, :, None, None]) / (nC + bins.M_SHRINK)
    return PC.reshape(-1)


def table_sha256(table):
    """SHA-256 of the table as little-endian float64 bytes."""
    return hashlib.sha256(np.asarray(table, dtype="<f8").tobytes()).hexdigest()


def load_static_table(path, *, sha256, table_sha256_expected=None, tokenizer_sha256=None):
    """Load the acceptance-table file, check its hashes and schema, return the read-only float64[NBIN] table.

    ``sha256``: of the file. ``table_sha256_expected``: of the smoothed table (None: not checked).
    ``tokenizer_sha256``: when given, the ``tokenizer_id`` of the file must end with it.
    """
    if file_sha256(path) != sha256:
        raise ValueError(f"acceptance table SHA256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"schema_version", "bin_schema_sha256", "metadata_json", "counts"}:
            raise ValueError("unexpected acceptance table fields")
        if data["schema_version"].item() != SCHEMA_VERSION:
            raise ValueError("unsupported acceptance table schema_version")
        if data["bin_schema_sha256"].item() != bins.BIN_SCHEMA_SHA256:
            raise ValueError("acceptance table bin/shrinkage schema differs from echotree.drafter.bins")
        metadata = json.loads(str(data["metadata_json"].item()))
        counts = data["counts"]
    if tokenizer_sha256 is not None and not str(metadata["tokenizer_id"]).endswith(tokenizer_sha256):
        raise ValueError("the acceptance counts were taken with a different tokenizer")
    table = smooth_counts(counts)
    if not (np.isfinite(table).all() and (table >= 0).all() and (table <= 1).all()):
        raise ValueError("table must hold finite probabilities")
    if table_sha256_expected is not None and table_sha256(table) != table_sha256_expected:
        raise ValueError("smoothed table SHA256 mismatch")
    return np.frombuffer(table.tobytes(), dtype=np.float64)
