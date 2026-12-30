"""Bins of the acceptance table (the acceptance rates of intra-task candidate nodes).

A node of the candidate prefix tree is described by five integer features: its depth, the match length of its
owner candidate (how many tokens before the candidate's occurrence of the anchor equal the current context), how
many candidates share the node, the pool size, and the owner's rank in the pool; plus the owner's source
category. The owner of a node is the best-ranked candidate that passes through it. Each feature is mapped to a
bin and the bins are combined into one index into a table of ``NBIN`` acceptance probabilities (see
``prior.py``).

``BIN_SCHEMA_SHA256`` identifies the bin edges, the number of categories and the shrinkage strength. The
acceptance-table file stores the same hash, and ``prior.load_static_table`` refuses a file whose hash differs.
"""
import hashlib
import json

import numba
import numpy as np


def edges_to_map(edges, vmax):
    """Bin index of every integer 0..vmax: the first bin whose upper edge is >= value (else the last bin)."""
    out = np.zeros(vmax + 1, np.int64)
    for value in range(vmax + 1):
        b = 0
        while b < len(edges) - 1 and value > edges[b]:
            b += 1
        out[value] = b
    return out


# Upper bin edges of each feature. BT, BL, BC, BK and BR below are the lookup arrays (value -> bin index).
EDGES = {
    "depth": [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64],   # BT (depth of the node)
    "match": [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 64],            # BL (owner match length, capped at 64)
    "members": [1, 2, 4, 8, 16, 32, 64],                                  # BC (candidates sharing the node)
    "pool": [1, 3, 7, 15, 31, 63, 64],                                    # BK (pool size k)
    "rank": [0, 1, 3, 7, 15, 31, 63],                                     # BR (owner rank in the pool)
}
BT = edges_to_map(EDGES["depth"], 64)
BL = edges_to_map(EDGES["match"], 64)
BC = edges_to_map(EDGES["members"], 64)
BK = edges_to_map(EDGES["pool"], 64)
BR = edges_to_map(EDGES["rank"], 63)
# NCAT: source categories of a candidate (2 = an earlier response, 3 = the current response; 0 and 1 are unused)
NT, NL, NC, NK, NR, NCAT = BT.max() + 1, BL.max() + 1, BC.max() + 1, BK.max() + 1, BR.max() + 1, 4
NBIN = int(NT * NL * NC * NK * NR * NCAT)  # 16*14*7*7*7*4 = 307328
M_SHRINK = 20.0  # hierarchical shrinkage strength used to smooth the acceptance counts (prior.smooth_counts)

BIN_SCHEMA = {
    "BT": BT.tolist(), "BL": BL.tolist(), "BC": BC.tolist(), "BK": BK.tolist(), "BR": BR.tolist(),
    "NCAT": int(NCAT), "NBIN": NBIN, "M_SHRINK": float(M_SHRINK), "level": "C",
}
BIN_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(BIN_SCHEMA, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@numba.njit(cache=True)
def node_bin(depth, owner_match, members, pool_size, owner_rank, owner_category):
    """Table index of one node of the candidate prefix tree (a category >= 4 is folded to 0).

    The index is the mixed-radix number (depth bin, match bin, members bin, pool bin, rank bin, category), most
    significant digit first, so the table reshapes to ``(NT, NL, NC, NK, NR, NCAT)``.
    """
    category = owner_category if owner_category < 4 else 0
    index = BT[depth] * NL + BL[min(owner_match, 64)]
    index = index * NC + BC[members]
    index = index * NK + BK[pool_size]
    index = index * NR + BR[owner_rank]
    return index * 4 + category
