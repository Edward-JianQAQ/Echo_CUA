"""Trajectory files: parsing, episodes, text encoding, the tokenizer digest and the task split.

Run: ``python tests/test_train_trajectories.py`` (or with pytest).
"""
import hashlib
import json
import tempfile
from pathlib import Path

from train_helpers import raises, write_jsonl, write_tokenizer      # first: import paths and thread limits

from echotree.train.trajectories import (TOKENIZER_FILES, Response, group_episodes, hash_order, read_task_list,
                                read_trajectories, split_tasks, text_encoder, tokenizer_sha256)


def test_rows_are_sorted_and_grouped_into_episodes():
    rows = [{"task": "b", "step": 2, "token_ids": [7, 8]},
            {"task": "a", "run": "r2", "step": 1, "token_ids": [5]},
            {"task": "b", "step": 1, "token_ids": [6]},
            {"task": "a", "run": "r1", "step": 10, "token_ids": [4]},
            {"task": "a", "run": "r1", "step": 9, "token_ids": [3]}]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n   \n")       # blank lines are skipped
        responses = read_trajectories(path)
    assert responses == [Response("a", "r1", 9, (3,)), Response("a", "r1", 10, (4,)), Response("a", "r2", 1, (5,)),
                         Response("b", "", 1, (6,)), Response("b", "", 2, (7, 8))]
    episodes = group_episodes(reversed(responses))
    assert list(episodes) == [("a", "r1"), ("a", "r2"), ("b", "")]
    assert [r.tokens for r in episodes[("b", "")]] == [(6,), (7, 8)]


def test_invalid_rows_are_refused_with_their_line():
    good = {"task": "a", "step": 1, "token_ids": [1, 2]}
    bad_rows = [[1, 2],                                           # not an object
                {**good, "task": ""}, {**good, "task": 3},
                {**good, "step": "1"}, {**good, "step": True}, {"task": "a", "token_ids": [1]},
                {**good, "run": 2},
                {"task": "a", "step": 1},                         # neither response nor token_ids
                {**good, "response": "text"},                     # both
                {**good, "token_ids": []}, {**good, "token_ids": [1, -2]}, {**good, "token_ids": [1.5]},
                {**good, "token_ids": "12"},
                {"task": "a", "step": 1, "response": ""}]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.jsonl"
        for row in bad_rows:
            write_jsonl(path, [good | {"step": 5}, row])
            assert ":2: " in raises(ValueError, read_trajectories, path, encode=lambda text: [1]), row
        path.write_text(json.dumps(good) + "\n{not json\n")
        assert ":2: " in raises(ValueError, read_trajectories, path)
        write_jsonl(path, [good, {**good, "run": None}])                    # the same (task, run, step) twice
        assert "occurs twice" in raises(ValueError, read_trajectories, path)
        write_jsonl(path, [good, {**good, "run": "other"}])                 # another run: another episode
        assert len(read_trajectories(path)) == 2
        path.write_text("\n")
        assert "no responses" in raises(ValueError, read_trajectories, path)


def test_text_is_encoded_without_special_tokens_and_the_stop_token_is_optional():
    rows = [{"task": "a", "step": 1, "response": "click the blue button"},
            {"task": "a", "step": 2, "token_ids": [4, 9, 9]},
            {"task": "a", "step": 3, "response": "type the unknown word"}]
    with tempfile.TemporaryDirectory() as folder:
        tokenizer = write_tokenizer(Path(folder) / "tokenizer", ["click", "the", "blue", "button", "type"])
        path = write_jsonl(Path(folder) / "t.jsonl", rows)
        encode = text_encoder(tokenizer)
        plain = read_trajectories(path, encode=encode, stop_token_id=77)
        ended = read_trajectories(path, encode=encode, stop_token_id=77, append_stop_token=True)
        assert ":1: a tokenizer is needed" in raises(ValueError, read_trajectories, path)
        for stop_token_id in (None, -1):
            assert "needs a stop token id" in raises(ValueError, read_trajectories, path, encode=encode,
                                                     stop_token_id=stop_token_id, append_stop_token=True)

        def unavailable(text):
            raise ValueError("the tokenizer cannot be loaded")

        # an error of the encoder is reported as it is, not as an error of a line
        assert raises(ValueError, read_trajectories, path, encode=unavailable) == "the tokenizer cannot be loaded"
        only_ids = write_jsonl(Path(folder) / "ids.jsonl", rows[1:2])
        unused = text_encoder(str(Path(folder) / "no-such-tokenizer"))       # never loaded: the file has no text
        assert [r.tokens for r in read_trajectories(only_ids, encode=unused)] == [(4, 9, 9)]
    assert [r.tokens for r in plain] == [(1, 2, 3, 4), (4, 9, 9), (5, 2, 0, 0)]
    # only text responses get the stop token; recorded token ids are used as they are
    assert [r.tokens for r in ended] == [(1, 2, 3, 4, 77), (4, 9, 9), (5, 2, 0, 0, 77)]


def test_tokenizer_digest_follows_the_tokenizer_files():
    def expected(folder, names):
        files = {name: hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() for name in names}
        return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    with tempfile.TemporaryDirectory() as folder:
        one = write_tokenizer(Path(folder) / "one", ["click", "type"])
        same = write_tokenizer(Path(folder) / "same", ["click", "type"])
        other = write_tokenizer(Path(folder) / "other", ["click", "scroll"])
        names = [name for name in TOKENIZER_FILES if (Path(one) / name).is_file()]
        assert {"tokenizer.json", "tokenizer_config.json"} <= set(names)
        digest = tokenizer_sha256(one)
        assert digest == expected(one, names) == tokenizer_sha256(same) and len(digest) == 64
        assert tokenizer_sha256(other) != digest
        (Path(one) / "notes.txt").write_text("not a tokenizer file")
        assert tokenizer_sha256(one) == digest
        (Path(one) / "tokenization_custom.py").write_text("# tokenizer code shipped with the model\n")
        assert tokenizer_sha256(one) == expected(one, names + ["tokenization_custom.py"]) != digest


def test_split_by_listed_tasks_or_by_a_fraction():
    tasks = [f"task-{i:02d}" for i in range(20)]
    train, val = split_tasks(tasks, val_tasks=["task-03", "task-07"])
    assert val == {"task-03", "task-07"} and train == set(tasks) - val
    order = sorted(tasks, key=lambda task: hashlib.sha256(task.encode()).hexdigest())
    assert hash_order(reversed(tasks)) == order
    train, val = split_tasks(tasks, val_fraction=0.25)
    assert val == set(order[:5]) and train == set(order[5:])
    assert split_tasks(reversed(tasks), val_fraction=0.25) == (train, val)      # the input order does not matter
    assert len(split_tasks(tasks, val_fraction=0.01)[1]) == 1                   # at least one validation task
    assert "not in the trajectories" in raises(ValueError, split_tasks, tasks, val_tasks=["task-03", "nope"])
    raises(ValueError, split_tasks, tasks)
    raises(ValueError, split_tasks, tasks, val_tasks=["task-03"], val_fraction=0.2)
    raises(ValueError, split_tasks, tasks, val_fraction=1.0)
    raises(ValueError, split_tasks, tasks, val_tasks=tasks)                     # no training task left
    raises(ValueError, split_tasks, tasks, val_tasks=[])
    raises(ValueError, split_tasks, ["only"], val_fraction=0.5)


def test_task_list_file():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "val.txt"
        path.write_text("task-b\n\n  task-a  \n")
        assert read_task_list(path) == ["task-b", "task-a"]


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
