"""Cross-task GRU drafter: windows, learning-rate schedule, a small CPU training and its files.

Run: ``python tests/test_train_gru.py`` (or with pytest).
"""
import inspect
import json
import math
import tempfile
from pathlib import Path

from train_helpers import raises, synthetic_rows, write_jsonl      # first: import paths, thread limits, numba cache

import numpy as np
import torch

from echotree.drafter.student import VOCAB, Student, StudentDrafter, load_shortlist
from echotree.train import gru
from echotree.train.__main__ import build_parser
from echotree.train.gru import GRU_FILE, SHORTLIST_FILE, TRAINING_FILE, learning_rate, shortlist_ids, train_gru, windows
from echotree.train.trajectories import Response, read_trajectories


def test_defaults_are_the_published_recipe():
    """A two-layer GRU of width 512 with 81.2M parameters; four epochs of 64-token windows, batch 64, peak
    learning rate 2e-3, weight decay 0.01, gradient clipping at 1.0, 200 warm-up steps."""
    recipe = {"width": 512, "layers": 2, "epochs": 4, "batch_size": 64, "lr": 2e-3, "weight_decay": 0.01,
              "clip": 1.0, "warmup_steps": 200}
    defaults = {name: parameter.default for name, parameter in inspect.signature(train_gru).parameters.items()}
    assert {name: defaults[name] for name in recipe} == recipe
    options = build_parser().parse_args(["gru", "--trajectories", "t.jsonl", "--val-fraction", "0.1", "--out", "out"])
    assert {name: getattr(options, name) for name in recipe} == recipe and options.seed == defaults["seed"]
    assert (gru.WINDOW, gru.MIN_WINDOW_TOKENS, gru.EMBEDDING_STD) == (64, 9, 0.04)
    model = gru.TrainableGRU(recipe["width"], recipe["layers"])
    assert isinstance(model, Student) and model.embedding.weight.shape == (VOCAB, 512)
    assert round(sum(parameter.numel() for parameter in model.parameters()) / 1e6, 1) == 81.2


def test_windows_cover_a_response_in_blocks_of_64_pairs():
    x, y = windows([range(150)])
    assert x.shape == y.shape == (3, 64) and x.dtype == y.dtype == np.int64
    assert x[0].tolist() == list(range(64)) and y[0].tolist() == list(range(1, 65))
    assert x[1].tolist() == list(range(64, 128)) and y[1].tolist() == list(range(65, 129))
    assert x[2].tolist() == list(range(128, 149)) + [0] * 43            # the tail is padded ...
    assert y[2].tolist() == list(range(129, 150)) + [-100] * 43         # ... and its padding is not a target
    assert len(windows([range(65)])[0]) == 1 and (windows([range(65)])[1] != -100).all()
    assert len(windows([range(70)])[0]) == 1                            # a tail of 6 tokens is left out
    x, y = windows([range(8), range(9), range(73)])                     # 8 tokens: no window; 9: one; 73: two
    assert len(x) == 3 and (y != -100).sum(1).tolist() == [8, 64, 8]
    raises(ValueError, windows, [range(8)])


def test_learning_rate_warms_up_then_decays_to_a_tenth_of_the_peak():
    rate = lambda step, total=1000: learning_rate(step, total, peak=2e-3, warmup_steps=200)
    assert rate(1) == 2e-3 / 200 and rate(100) == 1e-3 and rate(200) == 2e-3
    assert math.isclose(rate(600), 2e-3 * 0.55) and math.isclose(rate(1000), 2e-4)
    rates = [rate(step) for step in range(1, 1001)]
    assert rates[:200] == sorted(rates[:200]) and rates[199:] == sorted(rates[199:], reverse=True)
    assert rate(150, total=150) == 2e-3 * 150 / 200                     # a run shorter than the warm-up
    assert learning_rate(1, 10, peak=1.0, warmup_steps=0) == 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.1))


def test_shortlist_is_the_sorted_training_tokens_plus_the_given_ids():
    assert shortlist_ids([(5, 3, 5), (9,)], extra_ids=[7, 3]) == [3, 5, 7, 9]
    assert shortlist_ids([[2, 1]]) == [1, 2]


def test_training_writes_a_drafter_that_loads():
    rows = synthetic_rows(seed=7, vocabularies=(100, 100, 100, 100), steps=4)
    train_tasks, val_tasks = {"task-0", "task-1", "task-2"}, {"task-3"}
    lines = []
    with tempfile.TemporaryDirectory() as folder:
        responses = read_trajectories(write_jsonl(Path(folder) / "t.jsonl", rows))
        out = Path(folder) / "out"
        summary = train_gru(responses, train_tasks, val_tasks, out, width=16, layers=2, epochs=2, batch_size=4,
                            lr=0.02, warmup_steps=2, seed=3, threads=1, shortlist_extra_ids=[5, 3],
                            log=lines.append)
        assert sorted(p.name for p in out.iterdir()) == sorted([GRU_FILE, SHORTLIST_FILE, TRAINING_FILE])
        assert json.loads((out / TRAINING_FILE).read_text()) == summary

        # the shortlist: every token of the training responses and the given ids, as the drafter requires them
        train_tokens = {t for row in rows if row["task"] in train_tasks for t in row["token_ids"]}
        ids = sorted(train_tokens | {3, 5})
        assert (out / SHORTLIST_FILE).read_text() == json.dumps({"ids": ids}) + "\n"
        assert load_shortlist(out / SHORTLIST_FILE, sha256=summary["shortlist"]["sha256"]) == ids

        # the checkpoint: plain tensors that the drafter loads, with the trained width and depth
        blob = torch.load(out / GRU_FILE, map_location="cpu", weights_only=True)
        assert blob["config"] == {"width": 16, "layers": 2, "vocab": VOCAB}
        state = blob["state_dict"]
        assert state["embedding.weight"].shape == (VOCAB, 16) and state["bias"].shape == (VOCAB,)
        assert summary["parameters"] == sum(value.numel() for value in state.values())
        drafter = StudentDrafter(out / GRU_FILE, sha256=summary["gru"]["sha256"], device="cpu", shortlist=ids)
        assert drafter.model.rnn.num_layers == 2 and drafter.model.embedding.weight.shape[1] == 16
        prefix = next(r.tokens for r in responses if r.task == "task-3")[:20]
        chain, alternatives = drafter.propose(prefix)
        assert len(chain) == 4 and len(alternatives) == 64 and len(set(alternatives)) == 64
        assert set(chain) | set(alternatives) <= set(ids)
        # trained on these tokens, the GRU ranks them above the rest of the vocabulary
        whole = StudentDrafter(out / GRU_FILE, device="cpu").propose(prefix)
        assert set(whole[0]) | set(whole[1]) <= train_tokens

    # the summary: settings, data sizes, steps of two epochs, a falling loss, validation metrics
    assert summary["settings"] == {"width": 16, "layers": 2, "epochs": 2, "batch_size": 4, "lr": 0.02,
                                   "weight_decay": 0.01, "clip": 1.0, "warmup_steps": 2, "seed": 3, "window": 64,
                                   "device": "cpu"}
    assert summary["train"]["tasks"] == sorted(train_tasks) and summary["validation"]["tasks"] == ["task-3"]
    assert summary["train"]["responses"] == 16 and summary["validation"]["responses"] == 4
    assert summary["steps"] == math.ceil(2 * summary["train"]["windows"] / 4) > 8
    curve = summary["loss_curve"]
    assert [row["step"] for row in curve] == [1, summary["steps"]] == [json.loads(line)["step"] for line in lines]
    assert abs(curve[0]["loss"] - math.log(VOCAB)) < 0.5 and curve[-1]["loss"] < curve[0]["loss"] - 1
    validation = summary["validation"]
    assert validation["cross_entropy"] < math.log(VOCAB) - 1 and 0 <= validation["top1"] <= 1
    # targets of a response of n tokens: its n - 1 next tokens, without a tail window of fewer than 9 tokens
    targets = lambda n: (n - 1) - ((n - 1) % 64 if (n - 1) % 64 < 8 else 0)
    assert validation["tokens"] == sum(targets(len(r.tokens)) for r in responses if r.task in val_tasks)
    assert summary["train"]["tokens"] == sum(targets(len(r.tokens)) for r in responses if r.task in train_tasks)
    assert summary["trained_tokens"] > summary["train"]["tokens"]           # two epochs
    assert 0 < validation["shortlist_coverage"] <= 1 and summary["shortlist"]["ids"] == len(ids)


def test_inputs_are_checked_before_training():
    responses = [Response("a", "", 1, tuple(range(100, 180))), Response("b", "", 1, tuple(range(100, 180)))]
    steps = []

    def refused(error, responses, train_tasks, val_tasks, out, **settings):
        """The message of the error that stops ``train_gru`` before its first step."""
        message = raises(error, train_gru, responses, train_tasks, val_tasks, out, log=steps.append,
                         **{"width": 8, "batch_size": 1, "epochs": 0.1, **settings})
        assert not steps
        return message

    with tempfile.TemporaryDirectory() as folder:
        few_ids = [Response("a", "", 1, tuple(range(20))), responses[1]]
        assert "at least 64" in refused(ValueError, few_ids, {"a"}, {"b"}, folder)
        outside = [responses[0], Response("b", "", 1, (1, 2, VOCAB))]
        assert f"token id {VOCAB} is outside" in refused(ValueError, outside, {"a"}, {"b"}, folder)
        assert f"token id {VOCAB} is outside" in refused(ValueError, outside, {"b"}, {"a"}, folder)
        for extra_id in (-1, VOCAB + 5):
            assert f"token id {extra_id} is outside" in refused(ValueError, responses, {"a"}, {"b"}, folder,
                                                                shortlist_extra_ids=[extra_id])
        assert "at least one response each" in refused(ValueError, responses, {"a"}, {"c"}, folder)
        for settings in ({"epochs": 0}, {"batch_size": 0}):
            assert "must be positive" in refused(ValueError, responses, {"a"}, {"b"}, folder, **settings)
        assert not list(Path(folder).iterdir())
        (Path(folder) / "file").write_text("")          # a path that cannot be the output folder
        refused(OSError, responses, {"a"}, {"b"}, Path(folder) / "file")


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
