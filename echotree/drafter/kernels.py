"""Numba kernels of intra-task retrieval: candidate pool, best-first candidate tree, shorter chain draft.

Arithmetic: int64 ranking keys, float64 probabilities and costs.

Layout of the history string (see ``memory.py``): the earlier responses y1, y2, ... are concatenated as
``SEP*PAD, START, y1.., SEP, START, y2.., SEP, ..., SEP*PAD``.
"""
import numba
import numpy as np

from .bins import node_bin

START, SEP = -1, -2              # markers of the history string: response start; response end and padding
MATCH_WINDOW = 32                # longest match length that is counted
MAX_CONTINUATION = 64            # longest continuation copied from one candidate
POOL_SIZE = 64                   # candidates kept in a pool
MEMORY_PAD = MAX_CONTINUATION + 8  # separators before and after the history string
KEY_SCALE = 1 << 25              # ranking key = match length * KEY_SCALE + recency: the match length dominates
LIVE_BASE = KEY_SCALE - (1 << 20)  # recency offset of candidates from the current response: at an equal match
                                   # length they rank above every candidate from an earlier response
LIVE_CATEGORY = 3                # category of candidates taken from the current response


@numba.njit(cache=True)
def _insert(keys, ids, lens, n, key, idx, match):
    """Insert (key, idx, match) into the POOL_SIZE largest keys, kept in descending order; return the new count."""
    if n == POOL_SIZE and key <= keys[n - 1]:
        return n
    pos = n if n < POOL_SIZE else POOL_SIZE - 1
    while pos > 0 and keys[pos - 1] < key:
        if pos < POOL_SIZE:
            keys[pos] = keys[pos - 1]
            ids[pos] = ids[pos - 1]
            lens[pos] = lens[pos - 1]
        pos -= 1
    keys[pos] = key
    ids[pos] = idx
    lens[pos] = match
    return n + 1 if n < POOL_SIZE else n


@numba.njit(cache=True)
def build_pool(y, mem, index_tokens, index_positions, mem_category, C, AV, L, cat):
    """Fill the top-POOL_SIZE candidate continuations for the committed prefix ``y``; return their count.

    Let x = [START] + y and p = len(y). The anchor is x[p] = y[-1], the last committed token. Candidates are the
    earlier occurrences of the anchor: in the history string ``mem`` (every indexed position holding that token)
    and in y itself ("live" candidates: x[j] with 1 <= j < p). Each is ranked by key = L * KEY_SCALE + recency.
    The match length L counts how many tokens right before the occurrence equal the tokens right before the
    anchor (at most MATCH_WINDOW; for a candidate from the history the START marker counts as a token, so a match
    can include the start of the response). The recency is the position in the history string, or LIVE_BASE + j
    for a live candidate: at an equal L a live candidate ranks first, and a later occurrence ranks before an
    earlier one.

    Outputs, row r = rank r: ``C[r]`` holds the continuation after the candidate (``AV[r]`` tokens, at most
    MAX_CONTINUATION; a row from the history stops at the end of its response, a live row at the end of y),
    ``L[r]`` its match length and ``cat[r]`` its category (``mem_category`` of its position, or LIVE_CATEGORY).
    """
    p = len(y)
    anchor = y[p - 1]
    lo = np.searchsorted(index_tokens, anchor)
    hi = np.searchsorted(index_tokens, anchor, side='right')
    window = min(MATCH_WINDOW, p)
    keys = np.full(POOL_SIZE, -1, np.int64)
    ids = np.full(POOL_SIZE, -1, np.int64)
    lens = np.zeros(POOL_SIZE, np.int64)
    n = 0
    for c in range(lo, hi):  # candidates from the history, most recent first
        q = index_positions[c]
        match = 0
        for d in range(1, window + 1):
            xv = START if p - d == 0 else y[p - d - 1]
            if mem[q - d] == xv:
                match += 1
            else:
                break
        n = _insert(keys, ids, lens, n, match * KEY_SCALE + q, q, match)
    for j in range(1, p):  # live candidates: x[j] == anchor for 1 <= j < p
        if y[j - 1] != anchor:
            continue
        match = 0
        for d in range(1, window + 1):
            if j - d < 0:
                break
            xa = START if j - d == 0 else y[j - d - 1]
            xb = START if p - d == 0 else y[p - d - 1]
            if xa == xb:
                match += 1
            else:
                break
        n = _insert(keys, ids, lens, n, match * KEY_SCALE + LIVE_BASE + j, -1 - j, match)
    for r in range(n):
        idx = ids[r]
        if idx >= 0:
            av = 0
            while av < MAX_CONTINUATION and mem[idx + 1 + av] >= 0:
                C[r, av] = mem[idx + 1 + av]
                av += 1
            cat[r] = mem_category[idx]
        else:
            j = -1 - idx
            av = min(p - j, MAX_CONTINUATION)
            for t in range(av):
                C[r, t] = y[j + t]
            cat[r] = LIVE_CATEGORY
        AV[r] = av
        L[r] = lens[r]
    return n


@numba.njit(cache=True)
def select_tree(C, AV, L, cat, k, table, budget, out_tok, out_par, out_dep):
    """Best-first selection of at most ``budget`` nodes from the prefix tree of the k continuations.

    A tree node is the group of candidates (its members) that agree on their first ``depth`` tokens; its owner is
    the member with the smallest rank. Its acceptance rate is
    P = table[node_bin(depth, L[owner], number of members, k, owner, cat[owner])] and its path estimate is
    PE = min(P, PE(parent)), with PE(root) = 1. The tree is built lazily: only the children of the root and of
    the selected nodes exist. Each round selects the open node with the largest PE (ties: the smallest depth,
    then the smallest owner) and creates its children, one per distinct next token.

    Outputs, in selection order: ``out_tok`` (token), ``out_par`` (parent: 0 = the root, i = the i-th selected
    node, counted from 1) and ``out_dep`` (depth; 1 = a child of the root). Returns the number of selected nodes,
    which is smaller than ``budget`` only when the prefix tree has fewer nodes.
    """
    # Scratch arrays. nd_*: one entry per created node (node 0 = the root); members: the member lists of all
    # nodes, concatenated; g*: the groups of the node being expanded. A node has at most 64 members.
    max_nodes = 64 * (budget + 2) + 2
    nd_dep = np.zeros(max_nodes, np.int64)
    nd_tok = np.zeros(max_nodes, np.int64)
    nd_pe = np.zeros(max_nodes)          # float64
    nd_start = np.zeros(max_nodes, np.int64)
    nd_len = np.zeros(max_nodes, np.int64)
    nd_out = np.full(max_nodes, -1, np.int64)
    nd_par = np.full(max_nodes, -1, np.int64)
    alive = np.zeros(max_nodes, np.bool_)
    members = np.zeros(64 * (budget + 3), np.int64)
    gtok = np.zeros(64, np.int64)
    gcnt = np.zeros(64, np.int64)
    gstart = np.zeros(64, np.int64)
    gid = np.zeros(64, np.int64)
    for i in range(k):
        members[i] = i
    nn = 1
    nd_start[0] = 0
    nd_len[0] = k
    nd_pe[0] = 1.0
    nd_dep[0] = 0
    nd_out[0] = 0
    used = k
    u = 0
    nsel = 0
    while True:
        # Expand node u: group its members by their next token, in rank order.
        t = nd_dep[u] + 1
        ng = 0
        for a in range(nd_len[u]):
            i = members[nd_start[u] + a]
            if AV[i] < t:
                gid[a] = -1
                continue
            tok = C[i, t - 1]
            g = -1
            for b in range(ng):
                if gtok[b] == tok:
                    g = b
                    break
            if g < 0:
                g = ng
                gtok[g] = tok
                gcnt[g] = 0
                ng += 1
            gcnt[g] += 1
            gid[a] = g
        off = 0
        for g in range(ng):
            gstart[g] = used + off
            off += gcnt[g]
        fill = gstart[:ng].copy()
        for a in range(nd_len[u]):
            g = gid[a]
            if g >= 0:
                members[fill[g]] = members[nd_start[u] + a]
                fill[g] += 1
        for g in range(ng):
            v = nn
            nn += 1
            owner = members[gstart[g]]
            pr = table[node_bin(t, L[owner], gcnt[g], k, owner, cat[owner])]
            if pr > nd_pe[u]:
                pr = nd_pe[u]
            nd_dep[v] = t
            nd_tok[v] = gtok[g]
            nd_pe[v] = pr
            nd_start[v] = gstart[g]
            nd_len[v] = gcnt[g]
            nd_par[v] = u
            alive[v] = True
        used += off
        if nsel == budget:
            break
        # Pop the best alive node: PE desc, depth asc, owner asc.
        best = -1
        for v in range(1, nn):
            if alive[v]:
                if best < 0 or nd_pe[v] > nd_pe[best] or (nd_pe[v] == nd_pe[best] and (
                        nd_dep[v] < nd_dep[best] or (nd_dep[v] == nd_dep[best]
                                                     and members[nd_start[v]] < members[nd_start[best]]))):
                    best = v
        if best < 0:
            break
        alive[best] = False
        out_tok[nsel] = nd_tok[best]
        out_par[nsel] = nd_out[nd_par[best]]
        out_dep[nsel] = nd_dep[best]
        nsel += 1
        nd_out[best] = nsel
        u = best
        if nsel == budget:
            break
    return nsel


@numba.njit(cache=True, nogil=True)
def pair_lcp(tokens, available, k):
    """k x k common-prefix lengths of the pool continuations as uint8 (diagonal = own length)."""
    matrix = np.zeros((k, k), np.uint8)
    for i in range(k):
        matrix[i, i] = available[i]
        for j in range(i):
            depth = 0
            while depth < min(available[i], available[j]) and tokens[i, depth] == tokens[j, depth]:
                depth += 1
            matrix[i, j] = matrix[j, i] = depth
    return matrix


@numba.njit(cache=True)
def chain_select(k, L, AV, M, cat, table, base_cost, accept_cost, cap):
    """Best single continuation of the pool and its draft length: the shorter chain draft.

    ``M`` is the ``pair_lcp`` matrix. Along continuation ``owner`` the path estimate is
    PE(d) = min(table[bin(d)], PE(d - 1)), PE(0) = 1, with the node features of ``select_tree``: the node at
    depth d is shared by the candidates whose common prefix with ``owner`` is at least d tokens long, and depths
    shared with a better-ranked candidate take that candidate's estimates. E(d) = PE(1) + ... + PE(d) is the
    expected number of accepted tokens of a d-token draft. Such a draft is worth
    (1 + E) / (base_cost[d] + accept_cost[d] * E), the expected emitted tokens per unit of pass cost, and must
    beat 1 / base_cost[0] (a pass without a draft). Draft lengths run from 1 to min(AV[owner], cap). The
    comparison is a strict ``>``: among equal values the first (owner, depth) in loop order wins. Returns
    (owner, depth), or (-1, 0) if no draft beats the pass without a draft.
    """
    PE = np.zeros((64, 65), np.float64)
    best = 1.0 / base_cost[0]
    best_owner, best_depth = -1, 0
    for owner in range(k):
        gi, donor = 0, -1
        for j in range(owner):
            if M[owner, j] > gi:
                gi, donor = int(M[owner, j]), j
        av = min(int(AV[owner]), cap)
        for depth in range(1, min(gi, av) + 1):  # shared prefix: copy the donor's estimates
            PE[owner, depth] = PE[donor, depth]
        previous = 1.0 if gi == 0 else PE[donor, min(gi, cap)]
        for depth in range(gi + 1, av + 1):
            count = 0
            for j in range(k):
                count += int(M[owner, j] >= depth)
            b = node_bin(depth, int(L[owner]), count, k, owner, int(cat[owner]))
            previous = min(table[b], previous)
            PE[owner, depth] = previous
        E = 0.0
        for depth in range(1, av + 1):
            E += PE[owner, depth]
            cost = base_cost[depth] + accept_cost[depth] * E
            value = (1.0 + E) / cost
            if value > best:
                best, best_owner, best_depth = value, owner, depth
    return best_owner, best_depth
