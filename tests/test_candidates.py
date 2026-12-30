"""Draft candidates from intra-task history (the earlier responses of the same task, and the current response).

* the history index: layout, order, read-only snapshot;
* the candidate pool: up to 64 earlier continuations of the last token, ranked by backward match length, then the
  current response before earlier responses, then the most recent occurrence;
* the candidate tree: the 15 most likely nodes of the candidates' trie under the acceptance rates;
* the chain drafted near the output and context limits: one candidate and a length chosen with the pass costs;
* the hybrid speculation tree: candidate-tree nodes, the GRU drafter's chain and its ranked first tokens, merged
  in four stages;
* the tree container: BFS order, ancestor masks, padding, and the greedy walk, which emits exactly the tokens the
  target model would emit by itself.

The numba kernels are compared with plain-Python statements of their rules on random histories.
"""
import os
import random
import sys
from pathlib import Path

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import MemoryIndex, TreeSpec, bins, make_tree_spec  # noqa: E402
from echotree.drafter.echo import build_candidate_pool, echo_chain, echo_tree  # noqa: E402
from echotree.drafter.mix import mix_spec  # noqa: E402

STOP = fakes.STOP
SEP, START, PAD = -2, -1, 72          # markers and padding of the history string


# ---- the history index ----------------------------------------------------------------------------------------------
def test_history_index_layout():
    empty = MemoryIndex.from_replies([])
    assert empty.tokens.tolist() == [SEP] * (2 * PAD) and empty.categories.tolist() == [-1] * (2 * PAD)
    assert len(empty.index_tokens) == len(empty.index_positions) == 0
    index = MemoryIndex.from_replies([(5, 6, STOP), (6, 5, 7)])
    assert index.tokens.tolist() == [SEP] * PAD + [START, 5, 6, STOP, SEP, START, 6, 5, 7, SEP] + [SEP] * PAD
    assert index.categories.tolist() == [-1] * PAD + [2, 2, 2, 2, -1, 2, 2, 2, 2, -1] + [-1] * PAD
    # indexed: every token that has a successor; the positions of one token, most recent first
    indexed = list(zip(index.index_tokens.tolist(), index.index_positions.tolist()))
    assert indexed == [(5, 79), (5, 73), (6, 78), (6, 74)]
    for array in (index.tokens, index.index_tokens, index.index_positions, index.categories):
        assert not array.flags.writeable
    fakes.raises(ValueError, MemoryIndex.from_replies, [(1, -3)])


# ---- the candidate pool ---------------------------------------------------------------------------------------------
def pool_rows(pool):
    """[(continuation, backward match length, source)] in rank order; source 2 = an earlier response, 3 = the
    current response."""
    return [(tuple(pool.tokens[r, :pool.available[r]].tolist()), int(pool.match_length[r]), int(pool.category[r]))
            for r in range(pool.size)]


def test_candidate_pool_order():
    history = MemoryIndex.from_replies([(42, 7, 3, 50), (7, 3, 40), (7, 3, 41)])
    pool = build_candidate_pool((7, 3, 42, 7, 3), history)
    assert pool_rows(pool) == [
        ((50,), 2, 2),              # "42 7 3" matched two tokens back: the longest match first, wherever it is
        ((42, 7, 3), 1, 3),         # equal matches: the current response first,
        ((41,), 1, 2),              # then the most recent earlier response,
        ((40,), 1, 2)]              # then older ones
    # the start of a response counts as a match: a response that began the same way comes first
    history = MemoryIndex.from_replies([(7, 3, 40), (9, 7, 3, 60)])
    assert pool_rows(build_candidate_pool((7, 3), history)) == [((40,), 2, 2), ((60,), 1, 2)]
    # a continuation ends with its response; an occurrence at the very end of a response has none
    history = MemoryIndex.from_replies([(1, 2, 3, STOP), (4, 2)])
    assert pool_rows(build_candidate_pool((9, 2), history)) == [((3, STOP), 0, 2)]
    assert build_candidate_pool((9, 8), history).size == 0
    fakes.raises(ValueError, build_candidate_pool, (), history)
    fakes.raises(ValueError, build_candidate_pool, (2, -1), history)


def test_candidate_pool_limits():
    response = tuple(range(1000, 1100))
    history = MemoryIndex.from_replies([response])
    (tokens, match, _), = pool_rows(build_candidate_pool(response[:50], history))
    assert tokens == response[50:] and match == 32                    # at most 32 tokens are matched backwards
    (tokens, match, _), = pool_rows(build_candidate_pool(response[:10], history))
    assert tokens == response[10:74] and match == 10                  # at most 64 tokens are copied
    history = MemoryIndex.from_replies([(5, 100 + i) for i in range(70)])
    rows = pool_rows(build_candidate_pool((5,), history))             # 70 occurrences: the 64 most recent are kept
    assert [tokens for tokens, _, _ in rows] == [(100 + i,) for i in range(69, 5, -1)]


def reference_pool(output, responses):
    """The pool rule in plain Python: [(continuation, backward match length, source)] in rank order."""
    x = [START] + list(output)                  # the current response behind its start marker
    p = len(output)
    limit = min(32, p)

    def match(before):                          # tokens that ``before`` and x[:p] share at their ends
        n = 0
        while n < limit and n < len(before) and before[-1 - n] == x[p - 1 - n]:
            n += 1
        return n
    found = []                                  # (match, in the current response, recency, continuation, source)
    for number, response in enumerate(responses):
        s = [START] + list(response)
        found += [(match(s[:i]), 0, (number, i), tuple(s[i + 1:i + 65]), 2)
                  for i in range(1, len(s) - 1) if s[i] == x[p]]
    found += [(match(x[:j]), 1, (0, j), tuple(x[j + 1:j + 65]), 3) for j in range(1, p) if x[j] == x[p]]
    found.sort(key=lambda candidate: candidate[:3], reverse=True)
    return [(tokens, length, source) for length, _, _, tokens, source in found[:64]]


def random_history(rng):
    """An output and earlier responses over a few tokens, built from shared pieces: the last token recurs often,
    and matches of every length occur."""
    vocabulary = rng.choice((3, 4, 6, 30))
    pieces = [tuple(rng.randrange(1, vocabulary) for _ in range(rng.randrange(2, 12))) for _ in range(6)]

    def response():
        return sum((rng.choice(pieces) for _ in range(rng.randrange(1, 9))), ())
    responses = [response() for _ in range(rng.randrange(0, 7))]
    source = rng.choice(responses) if responses and rng.random() < 0.5 else response()
    return source[:rng.randrange(1, len(source) + 1)], responses


def test_candidate_pool_equals_the_plain_rule():
    rng = random.Random(1)
    full = from_output = longest = 0
    for _ in range(300):
        output, responses = random_history(rng)
        rows = pool_rows(build_candidate_pool(output, MemoryIndex.from_replies(responses)))
        assert rows == reference_pool(output, responses)
        full += len(rows) == 64
        from_output += any(source == 3 for _, _, source in rows)
        longest += any(match == 32 for _, match, _ in rows)
    assert full > 10 and from_output > 100 and longest > 10, (full, from_output, longest)


# ---- acceptance-rate bins -------------------------------------------------------------------------------------------
def reference_bin(depth, match, members, pool, rank, source):
    """The table index of a candidate node from the bin edges: per feature, the first bin whose upper edge is not
    below the value."""
    index = 0
    for name, value in (("depth", depth), ("match", min(match, 64)), ("members", members), ("pool", pool),
                        ("rank", rank)):
        edges = bins.EDGES[name]
        index = index * len(edges) + next((b for b, edge in enumerate(edges) if value <= edge), len(edges) - 1)
    return index * 4 + source


def test_acceptance_rate_bins():
    assert bins.NBIN == 16 * 14 * 7 * 7 * 7 * 4 == 307328
    assert bins.edges_to_map([1, 2, 4, 8], 8).tolist() == [0, 0, 1, 2, 2, 3, 3, 3, 3]
    rng = random.Random(2)
    seen = set()
    for _ in range(2000):
        node = (rng.randint(1, 64), rng.randint(0, 80), rng.randint(1, 64), rng.randint(1, 64), rng.randint(0, 63),
                rng.choice((2, 3)))
        index = int(bins.node_bin(*node))
        assert index == reference_bin(*node) and 0 <= index < bins.NBIN
        seen.add(index)
    assert len(seen) > 1000


# ---- the candidate tree ---------------------------------------------------------------------------------------------
def reference_tree(candidates, table, budget=15):
    """The best-first choice in plain Python. A trie node's estimate is min(its acceptance rate, its parent's
    estimate); its owner is the best-ranked candidate through it. Nodes are taken by estimate (highest first), then
    depth, then owner rank. Returns [(token, parent, depth)] in the order taken; parent 0 is the root."""
    nodes = []                                  # (estimate, depth, owner, token, parent node)

    def expand(members, depth, estimate, parent):
        groups = {}
        for rank in members:
            tokens = candidates[rank][0]
            if len(tokens) > depth:
                groups.setdefault(tokens[depth], []).append(rank)
        for token, group in groups.items():
            owner = group[0]
            _, match, source = candidates[owner]
            rate = table[reference_bin(depth + 1, match, len(group), len(candidates), owner, source)]
            node = len(nodes)
            nodes.append((min(rate, estimate), depth + 1, owner, token, parent))
            expand(group, depth + 1, min(rate, estimate), node)
    expand(range(len(candidates)), 0, 1.0, None)
    taken = sorted(range(len(nodes)), key=lambda i: (-nodes[i][0], nodes[i][1], nodes[i][2]))[:budget]
    number = {node: n + 1 for n, node in enumerate(taken)}
    return [(nodes[i][3], number.get(nodes[i][4], 0), nodes[i][1]) for i in taken]


def bfs_rows(root, taken):
    """(tokens, parents, depths) of the tree rows: the root, then the taken nodes by depth, then in the order
    taken."""
    order = sorted(range(len(taken)), key=lambda i: (taken[i][2], i))
    row = {0: 0, **{number + 1: position + 1 for position, number in enumerate(order)}}
    return ((root,) + tuple(taken[i][0] for i in order), (-1,) + tuple(row[taken[i][1]] for i in order),
            (0,) + tuple(taken[i][2] for i in order))


def test_candidate_tree_takes_the_most_likely_nodes():
    history = MemoryIndex.from_replies([(7, 1, 2, 3, 4), (7, 1, 2, 5), (7, 6)])
    pool = build_candidate_pool((7,), history)
    assert [tokens for tokens, _, _ in pool_rows(pool)] == [(6,), (1, 2, 5), (1, 2, 3, 4)]      # most recent first
    # equal rates everywhere: nodes are taken level by level, each level by the rank of the node's best candidate
    spec = echo_tree(pool, 7, fakes.acceptance_table(0.5))
    assert spec.tok[:spec.n_valid] == (7, 6, 1, 2, 5, 3, 4) and spec.parent[:spec.n_valid] == (-1, 0, 0, 2, 3, 3, 5)
    fakes.check_tree(spec)
    # nodes that two candidates share are accepted more often: the shared path "1 2" is taken before the lone "6"
    table = np.full((16, 14, 7, 7, 7, 4), 0.3)      # depth, match, candidates sharing the node, pool, rank, source
    table[:, :, 1:] = 0.8
    spec = echo_tree(pool, 7, table.reshape(-1), budget=3)
    assert spec.tok == (7, 1, 6, 2) and spec.parent == (-1, 0, 0, 1) and spec.n_valid == 4
    assert echo_tree(build_candidate_pool((9,), history), 9, fakes.acceptance_table()) is None    # nothing to copy


def test_candidate_tree_equals_the_plain_rule():
    rng = random.Random(3)
    sizes = set()
    for trial in range(150):
        output, responses = random_history(rng)
        pool = build_candidate_pool(output, MemoryIndex.from_replies(responses))
        table = np.random.default_rng(trial).random(bins.NBIN)
        if trial % 3 == 0:
            table = np.round(table, 1)                  # many equal estimates: the order then follows depth and rank
        spec = echo_tree(pool, output[-1], table)
        taken = reference_tree(pool_rows(pool), table)
        if not taken:
            assert spec is None
            continue
        n = len(taken) + 1
        assert spec.n_valid == n and (spec.tok[:n], spec.parent[:n], spec.depth[:n]) == bfs_rows(output[-1], taken)
        fakes.check_tree(spec)
        sizes.add(n)
    assert 16 in sizes and len(sizes) > 3, sizes


# ---- the chain near the limits --------------------------------------------------------------------------------------
def reference_chain(candidates, table, base, per_accepted, cap):
    """The chain rule in plain Python: with E = the sum of the estimates of a candidate's first d nodes, a d-token
    draft is worth (1 + E) / (base[d] + per_accepted[d] * E) tokens per unit of cost; the best one is drafted if it
    beats a pass without a draft, 1 / base[0]."""
    best, chain = 1.0 / base[0], None
    for tokens, _, _ in candidates:
        estimate, expected = 1.0, 0.0
        for depth in range(1, min(len(tokens), cap) + 1):
            members = [r for r, other in enumerate(candidates) if other[0][:depth] == tokens[:depth]]
            _, match, source = candidates[members[0]]
            rate = table[reference_bin(depth, match, len(members), len(candidates), members[0], source)]
            estimate = min(rate, estimate)
            expected += estimate
            value = (1.0 + expected) / (base[depth] + per_accepted[depth] * expected)
            if value > best:
                best, chain = value, tokens[:depth]
    return chain


def test_chain_is_drafted_when_it_pays():
    base, per_accepted = np.asarray(fakes.BASE_COST), np.asarray(fakes.ACCEPT_COST)
    response = tuple(range(1000, 1040))
    pool = build_candidate_pool(response[:5], MemoryIndex.from_replies([response]))
    likely, unlikely = fakes.acceptance_table(0.9), fakes.acceptance_table(0.01)
    for cap in (1, 4, 15):                      # likely tokens: as many as the limit allows
        assert echo_chain(pool, likely, base, per_accepted, cap) == response[5:5 + cap]
    # 1 % acceptance: two tokens do not pay, (1 + 0.02) / 1.13 < 1 / 1.1 of a pass without a draft; fifteen do
    assert echo_chain(pool, unlikely, base, per_accepted, 2) is None
    assert echo_chain(pool, unlikely, base, per_accepted, 15) == response[5:20]
    empty = build_candidate_pool((7,), MemoryIndex.from_replies([response]))
    assert echo_chain(empty, likely, base, per_accepted, 15) is None


def test_chain_equals_the_plain_rule():
    rng = random.Random(4)
    base, per_accepted = np.asarray(fakes.BASE_COST), np.asarray(fakes.ACCEPT_COST)
    lengths = set()
    for trial in range(150):
        output, responses = random_history(rng)
        pool = build_candidate_pool(output, MemoryIndex.from_replies(responses))
        table = np.random.default_rng(trial).random(bins.NBIN) * rng.choice((1.0, 0.3, 0.03))
        cap = rng.randint(1, 15)
        chain = echo_chain(pool, table, base, per_accepted, cap)
        assert chain == reference_chain(pool_rows(pool), table, base, per_accepted, cap)
        lengths.add(None if chain is None else len(chain))
    assert None in lengths and len(lengths) > 6, lengths


# ---- the hybrid speculation tree ------------------------------------------------------------------------------------
def test_hybrid_merge_order():
    a, b, c, d, e, f = 11, 12, 13, 14, 15, 16
    first_tokens = [a, b] + list(range(200, 264))               # the GRU drafter's 64 ranked first tokens (and a, b)
    candidates = make_tree_spec(99, [a, b, c], [0, 0, 1], [1, 1, 2])            # 99 -> {a -> c, b}
    spec = mix_spec(candidates, 99, (a, d, e, f), first_tokens)
    # candidate nodes a, b, c; the chain a d e f joins at a; first tokens fill the tree to 15 nodes
    assert spec.tok == (99, a, b, *range(200, 209), c, d, e, f)
    assert spec.parent == (-1,) + (0,) * 11 + (1, 1, 13, 14) and spec.n_valid == 16
    fakes.check_tree(spec)
    # 15 candidate nodes: the first 8, then the chain, then candidate nodes while they fit
    wide = make_tree_spec(99, list(range(300, 315)), [0] * 15, [1] * 15)
    spec = mix_spec(wide, 99, (a, d, e, f), first_tokens)
    assert spec.tok == (99, *range(300, 308), a, 308, 309, 310, d, e, f) and spec.n_valid == 16
    # one 15-token candidate path: its first 8 nodes, the chain, then 3 more nodes of the path fill the tree
    deep = make_tree_spec(99, list(range(300, 315)), list(range(15)), list(range(1, 16)))
    spec = mix_spec(deep, 99, (a, d, e, f), first_tokens)
    assert spec.tok == (99, 300, a, 301, d, 302, e, 303, f, *range(304, 311)) and spec.n_valid == 16
    assert spec.depth == (0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11)
    # no candidate tree: the chain and 11 first tokens
    spec = mix_spec(None, 99, (a, d, e, f), first_tokens)
    assert spec.tok == (99, a, b, *range(200, 210), d, e, f) and spec.parent == (-1,) + (0,) * 12 + (1, 13, 14)
    # without first tokens the tree may stay smaller; too few distinct first tokens are an error
    spec = mix_spec(candidates, 99, (a, d), ())
    assert spec.tok[:spec.n_valid] == (99, a, b, c, d) and spec.acc_tok[spec.n_valid:] == (-1,) * 11
    fakes.check_tree(spec)
    fakes.raises(RuntimeError, mix_spec, candidates, 99, (a, d), [a, b, 200])


def test_hybrid_tree_always_has_15_real_nodes():
    rng = random.Random(5)
    for _ in range(200):
        candidates = fakes.random_tree(rng, real=rng.randint(1, 15)) if rng.random() < 0.9 else None
        root = 7 if candidates is None else candidates.tok[0]
        chain = tuple(rng.randint(1000, 1060) for _ in range(4))
        first_tokens = [chain[0]] + rng.sample(range(1000, 1200), 63)
        spec = mix_spec(candidates, root, chain, first_tokens)
        fakes.check_tree(spec)
        assert spec.n_valid == 16 and spec.tok[0] == root
        paths = {spec.path_tokens(i) for i in range(1, 16)}
        chain_paths = {chain[:depth] for depth in range(1, 5)}
        assert chain_paths <= paths                     # the whole chain is always in the tree
        if candidates is not None:
            wanted = [candidates.path_tokens(i) for i in range(1, candidates.n_valid)]
            assert set(wanted[:8]) <= paths             # and so are the 8 shallowest candidate nodes
            if not set(wanted) <= paths:                # first tokens only fill what the candidates leave free
                assert paths <= set(wanted) | chain_paths


# ---- the tree container ---------------------------------------------------------------------------------------------
def test_tree_rows_are_in_bfs_order_and_padded():
    # nodes given in the order they were chosen: a, then a's child b, then the root's child c
    spec = make_tree_spec(7, [11, 12, 13], [0, 1, 0], [1, 2, 1], pad_to=6)
    assert spec == TreeSpec(tok=(7, 11, 13, 12, 0, 0), parent=(-1, 0, 0, 1, 0, 0), depth=(0, 1, 1, 2, 1, 1),
                            acc_tok=(7, 11, 13, 12, -1, -1), anc=(0b1, 0b11, 0b101, 0b1011, 0b10001, 0b100001),
                            n_valid=4)
    fakes.check_tree(spec, rows=6)
    assert spec.path_tokens(3) == (11, 12) and spec.path_tokens(0) == ()
    fakes.raises(ValueError, make_tree_spec, 7, [11, 12], [0], [1, 1])
    fakes.raises(ValueError, make_tree_spec, 7, [11, 12, 13], [0, 0, 0], [1, 1, 1], pad_to=3)
    good = dict(tok=(7, 11, 12), parent=(-1, 0, 1), depth=(0, 1, 2), acc_tok=(7, 11, 12), anc=(1, 3, 7), n_valid=3)
    TreeSpec(**good)
    for change in (dict(parent=(0, 0, 1)), dict(parent=(-1, 2, 1)), dict(depth=(0, 1, 1)), dict(anc=(1, 3, 5)),
                   dict(tok=(7, 11, -12)), dict(acc_tok=(7, 11, 13)), dict(n_valid=0), dict(n_valid=4),
                   dict(tok=(7, 11)), dict(n_valid=2), dict(parent=(-1, 0, 0), depth=(0, 1, 1), anc=(1, 3, 5),
                                                             tok=(7, 11, 11), acc_tok=(7, 11, 11))):
        fakes.raises(ValueError, TreeSpec, **{**good, **change})


def test_walk_accepts_matching_children_and_adds_one_token():
    spec = make_tree_spec(7, [1, 2, 3, 4], [0, 0, 1, 3], [1, 1, 2, 3])         # 7 -> {1 -> 3 -> 4, 2}
    top1 = [1, 3, 9, 4, 5] + [0] * 11
    assert spec.walk(top1) == ((1, 3, 4, 5), (0, 1, 3, 4))                    # three drafts accepted, then 5
    assert spec.walk([8] + [0] * 15) == ((8,), (0,))                          # nothing accepted: the target's token
    assert spec.walk([0] * 16) == ((0,), (0,))                                # padding rows hold 0 but accept nothing
    assert spec.walk(top1, eos_ids={3}) == ((1, 3), (0, 1, 3)) and spec.walk(top1, max_emitted=1) == ((1,), (0, 1))
    assert spec.accept((1, 3, 8)) == (0, 1, 3) and spec.accept((0,)) == (0,)
    fakes.raises(ValueError, spec.walk, top1[:5])
    fakes.raises(ValueError, spec.walk, [-1] + [0] * 15)


def test_walk_is_lossless():
    """Whatever the tree, the walk emits what token-by-token decoding of the same target emits: the accepted drafts
    are the target's own tokens, and one more target token follows them."""
    rng = random.Random(6)
    accepted = set()
    for _ in range(500):
        spec = fakes.random_tree(rng, rows=rng.choice((2, 5, 16, 16, 16)))
        top1 = fakes.model_top1(spec, rng)
        emitted, path = spec.walk(top1)
        assert emitted == fakes.sequential_decode(spec, top1)
        assert len(path) == len(emitted) and all(node < spec.n_valid for node in path)
        assert tuple(spec.tok[node] for node in path[1:]) == emitted[:-1] == spec.path_tokens(path[-1])
        assert spec.accept(emitted) == path
        accepted.add(len(path) - 1)
    assert len(accepted) > 8, accepted


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
