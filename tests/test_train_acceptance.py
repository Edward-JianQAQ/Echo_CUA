"""Intra-task acceptance rates: the node counts, the file format and its use by the drafter.

Run: ``python tests/test_train_acceptance.py`` (or with pytest).
"""
import json
import random
import tempfile
from pathlib import Path

from train_helpers import raises, synthetic_rows, write_jsonl      # first: import paths, thread limits, numba cache

import numpy as np

from echotree.drafter import CallParams, Drafter, TreeSpec, bins
from echotree.drafter.echo import build_candidate_pool
from echotree.drafter.memory import MemoryIndex
from echotree.drafter.prior import SCHEMA_VERSION, load_static_table, smooth_counts, table_sha256
from echotree.train import acceptance
from echotree.train.acceptance import build_acceptance, count_nodes, save_acceptance
from echotree.train.trajectories import Response, group_episodes, read_trajectories

TOKENIZER = "ab" * 32       # a tokenizer digest (64 hex characters)
MEMORY, LIVE = 2, 3         # candidate sources: an earlier response of the episode, the response itself


def _responses(rows):
    with tempfile.TemporaryDirectory() as folder:
        return read_trajectories(write_jsonl(Path(folder) / "t.jsonl", rows))


def test_worked_example():
    """Two small episodes counted by hand."""
    responses = [Response("x", "", 2, (1, 2, 3, 5)), Response("x", "", 1, (1, 2, 3, 4, 6)),
                 Response("y", "", 1, (7, 8, 7, 8))]
    counts, prefixes = count_nodes(responses)
    # Episode x, step 2: each prefix has one candidate, the same position of the step-1 response.
    #   after (1):       continuation 2 3 4 6, match 1 (the response start); the response goes on 2 3 5
    #   after (1, 2):    continuation 3 4 6,   match 2;                      the response goes on 3 5
    #   after (1, 2, 3): continuation 4 6,     match 3;                      the response goes on 5
    # Episode y: after (7, 8, 7) the first 7 is a candidate with continuation 8 7 and match 0; one token (8) is left.
    # node: (depth, match length, candidates sharing the node, candidates, rank, source) -> accepted
    nodes = {(1, 1, 1, 1, 0, MEMORY): 1, (2, 1, 1, 1, 0, MEMORY): 1, (3, 1, 1, 1, 0, MEMORY): 0,
             (4, 1, 1, 1, 0, MEMORY): 0,
             (1, 2, 1, 1, 0, MEMORY): 1, (2, 2, 1, 1, 0, MEMORY): 0, (3, 2, 1, 1, 0, MEMORY): 0,
             (1, 3, 1, 1, 0, MEMORY): 0, (2, 3, 1, 1, 0, MEMORY): 0,
             (1, 0, 1, 1, 0, LIVE): 1, (2, 0, 1, 1, 0, LIVE): 0}
    expected = np.zeros((bins.NBIN, 2), np.int64)
    for features, accepted in nodes.items():
        expected[bins.node_bin(*features), accepted] += 1
    assert np.array_equal(counts, expected) and counts.dtype == np.int64
    assert prefixes == 4 and counts.sum() == 11 and counts[:, 1].sum() == 4


def _plain_count(responses):
    """The same counts from the drafter's own candidate pools and a tree built node by node."""
    counts = np.zeros((bins.NBIN, 2), np.int64)
    for episode in group_episodes(responses).values():
        for index, response in enumerate(episode):
            memory = MemoryIndex.from_replies([earlier.tokens for earlier in episode[:index]])
            y = response.tokens
            for p in range(1, len(y)):
                pool = build_candidate_pool(y[:p], memory)
                nodes = {}      # (parent node, token) -> [node, depth, ranks of its candidates, on the recorded path]
                for rank in range(pool.size):
                    parent, on_path = 0, True
                    for depth, token in enumerate(pool.tokens[rank, :pool.available[rank]].tolist(), 1):
                        on_path = on_path and p + depth <= len(y) and y[p + depth - 1] == token
                        node = nodes.setdefault((parent, token), [len(nodes) + 1, depth, [], on_path])
                        node[2].append(rank)
                        parent = node[0]
                for _, depth, ranks, on_path in nodes.values():
                    owner = ranks[0]        # the best-ranked candidate through the node gives its features
                    index_ = bins.node_bin(depth, int(pool.match_length[owner]), len(ranks), pool.size, owner,
                                           int(pool.category[owner]))
                    counts[index_, int(on_path)] += 1
    return counts


def test_counts_equal_a_plain_count_over_the_drafter_trees():
    responses = _responses(synthetic_rows(seed=3, vocabularies=(5, 25), steps=2))
    counts, _ = count_nodes(responses)
    assert np.array_equal(counts, _plain_count(responses))
    assert counts[:, 0].sum() > 1000 and counts[:, 1].sum() > 1000


def test_workers_blocks_and_input_order_do_not_change_the_counts():
    rows = synthetic_rows(seed=1)
    responses = _responses(rows)
    assert len(responses) < acceptance.BLOCK
    counts, prefixes = count_nodes(responses)                                      # one block, this process
    assert (counts[:, 0] > 0).sum() > 500 and (counts[:, 1] > 0).sum() > 100       # many bins of both kinds
    random.Random(0).shuffle(rows)
    assert np.array_equal(count_nodes(_responses(rows))[0], counts)
    block, acceptance.BLOCK = acceptance.BLOCK, 4                                  # seven blocks
    try:
        for workers in (1, 2, 3):
            split_counts, split_prefixes = count_nodes(responses, workers=workers)
            assert np.array_equal(split_counts, counts) and split_prefixes == prefixes, workers
    finally:
        acceptance.BLOCK = block


def test_history_is_the_episode_only():
    """Runs and tasks do not see each other: the counts are the sum of the counts of the episodes."""
    responses = _responses(synthetic_rows(seed=2, vocabularies=(6, 6, 12), steps=3))
    episodes = group_episodes(responses)
    assert list(episodes) == [("task-0", "a"), ("task-0", "b"), ("task-1", ""), ("task-2", "")]
    total = sum(count_nodes(episode)[0] for episode in episodes.values())
    assert np.array_equal(count_nodes(responses)[0], total)
    single = [Response("one", "", index, r.tokens) for index, r in enumerate(responses)]   # one long episode
    assert not np.array_equal(count_nodes(single)[0], total)


def test_file_is_what_the_drafter_loads_and_its_bytes_are_reproducible():
    rows = synthetic_rows(seed=4, vocabularies=(8, 20), steps=3)
    responses = _responses(rows)
    with tempfile.TemporaryDirectory() as folder:
        first, second = Path(folder) / "first.npz", Path(folder) / "second.npz"
        summary = build_acceptance(responses, first, tokenizer_sha256=TOKENIZER)
        build_acceptance(reversed(responses), second, tokenizer_sha256=TOKENIZER, workers=2)
        assert first.read_bytes() == second.read_bytes()
        with np.load(first, allow_pickle=False) as data:
            assert set(data.files) == {"counts", "schema_version", "bin_schema_sha256", "metadata_json"}
            counts, metadata = data["counts"], json.loads(str(data["metadata_json"].item()))
            assert data["schema_version"].item() == SCHEMA_VERSION
            assert data["bin_schema_sha256"].item() == bins.BIN_SCHEMA_SHA256
        assert counts.dtype == np.int64 and counts.shape == (bins.NBIN, 2)
        assert np.array_equal(counts, count_nodes(responses)[0])
        assert metadata == {"tokenizer_id": "sha256:" + TOKENIZER, "tasks": ["task-0", "task-1"], "episodes": 3,
                            "responses": 9, "tokens": sum(len(row["token_ids"]) for row in rows),
                            "prefixes": summary["prefixes"], "nodes": int(counts.sum())}
        assert summary["nodes"] == counts.sum() and summary["accepted_nodes"] == counts[:, 1].sum() > 0
        table = load_static_table(first, sha256=summary["sha256"], table_sha256_expected=summary["table_sha256"],
                                  tokenizer_sha256=TOKENIZER)
        assert np.array_equal(table, smooth_counts(counts)) and table_sha256(table) == summary["table_sha256"]
        assert table.shape == (bins.NBIN,) and 0 <= table.min() and table.max() <= 1
        raises(ValueError, load_static_table, first, sha256=summary["sha256"], tokenizer_sha256="cd" * 32)
        raises(ValueError, save_acceptance, first, np.zeros((bins.NBIN, 2), np.int64), metadata)     # no node
        raises(ValueError, save_acceptance, first, counts.astype(np.int32), metadata)
        raises(ValueError, save_acceptance, first, counts, {})
        assert "no candidate nodes" in raises(ValueError, build_acceptance, [Response("t", "", 1, (1, 2, 3))],
                                              second, tokenizer_sha256=TOKENIZER)


def test_drafter_built_from_the_file_drafts_from_the_history():
    stop = 9
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "acceptance-rates.npz"
        summary = build_acceptance(_responses(synthetic_rows(seed=5, vocabularies=(8, 20), steps=3)), path,
                                   tokenizer_sha256=TOKENIZER)
        table = load_static_table(path, sha256=summary["sha256"], table_sha256_expected=summary["table_sha256"],
                                  tokenizer_sha256=TOKENIZER)
    drafter = Drafter(table, [1.0] + [1.1] * 15, [0.0001] * 16)     # intra-task history only
    params = CallParams(max_tokens=2048, stop_ids={stop})
    response = tuple(range(2000, 2060)) + (stop,)
    assert drafter.finish_call(drafter.begin_call("episode", params, prompt_len=100), response) == response
    call = drafter.begin_call("episode", params, prompt_len=100)
    draft = drafter.propose(call, response[:20])
    assert isinstance(draft, TreeSpec) and draft.n_valid == 16
    assert draft.tok == response[19:35]                              # the root, then the 15 tokens that followed it
    assert drafter.propose(call, (2000, 5)) is None                  # token 5 never occurred: nothing to draft


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
