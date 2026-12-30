"""The three commands end to end: text trajectories -> acceptance rates, GRU drafter, drafter configuration.

Run: ``python tests/test_train_cli.py`` (or with pytest).
"""
import contextlib
import hashlib
import io
import json
import tempfile
from pathlib import Path

from train_helpers import raises, synthetic_rows, write_jsonl, write_tokenizer      # first: paths, thread limits

import torch
import yaml

from echotree.drafter import CallParams, Drafter, TreeSpec, bins, kernels, memory
from echotree.train.__main__ import main
from echotree.train.config import write_drafter_config
from echotree.train.trajectories import tokenizer_sha256

STOP = 101       # the word tokenizer below uses ids 0..100
GRU_OPTIONS = ["--width", "16", "--epochs", "0.4", "--batch-size", "4", "--lr", "0.02", "--warmup-steps", "2",
               "--threads", "1", "--seed", "5"]


def _run(*arguments):
    """Run ``python -m echotree.train`` with these arguments; return the summary it prints."""
    with contextlib.redirect_stdout(io.StringIO()) as output:
        assert main([str(argument) for argument in arguments]) == 0
    return json.loads(output.getvalue()[output.getvalue().index("{\n"):])


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inputs(folder):
    """Text trajectories of four tasks, their tokenizer and a validation task list."""
    rows = [{key: value for key, value in row.items() if key != "token_ids"}
            | {"response": " ".join(f"w{token - 1000}" for token in row["token_ids"])}
            for row in synthetic_rows(seed=9, vocabularies=(100, 100, 100, 100), steps=3)]
    tokenizer = write_tokenizer(folder / "tokenizer", [f"w{index}" for index in range(100)])
    (folder / "val.txt").write_text("task-3\n")
    return write_jsonl(folder / "trajectories.jsonl", rows), tokenizer, folder / "val.txt"


def _base_config(folder, name="base.yaml", **echo):
    """A drafter configuration for another model, with the drafter's compiled constants and a small cost table."""
    costs = folder / "costs.json"
    costs.write_text(json.dumps({"schema_version": 1, "context_tokens": 9000,
                                 "rows": [{"kernel": "tree", "query_tokens": width,
                                           "cost_ar": cost, "accepted_token_cost_ar": 0.0001}
                                          for width, cost in ((1, 1.0), (16, 1.1))]}))
    doc = {"version": 1, "name": "base",
           "target": {"model": "example/base-model", "revision": "0123abc", "tokenizer_sha256": "0" * 64,
                      "max_model_len": 32768, "stop_token_ids": [STOP]},
           "draft": {"num_draft_tokens": 15, "dummy_token": 0},
           "echo": {"pool_size": kernels.POOL_SIZE, "max_continuation": kernels.MAX_CONTINUATION,
                    "match_window": kernels.MATCH_WINDOW, "memory_pad": kernels.MEMORY_PAD,
                    "reply_category": memory.REPLY_CATEGORY, "live_category": kernels.LIVE_CATEGORY,
                    "max_episodes": 64, "max_episode_tokens": 1 << 20,
                    "bins": {**bins.EDGES, "categories": int(bins.NCAT), "m_shrink": bins.M_SHRINK,
                             "schema_sha256": bins.BIN_SCHEMA_SHA256}, **echo},
           "mix": {"echo_prefix_nodes": 8},
           "gru": {"enabled": False, "chain_length": 4, "num_alternatives": 64, "context_window": 64,
                   "empty_context_token": 0, "mode": "stream", "cuda_graph": True},
           "artifacts": {"acceptance_rates": {"path": "other-model.npz", "sha256": "0" * 64, "table_sha256": "0" * 64},
                         "pass_costs": {"path": costs.name, "sha256": _sha256(costs)},
                         "gru": {"path": "other-model.pt", "sha256": "0" * 64},
                         "shortlist": {"path": "other-model.json", "sha256": "0" * 64}}}
    path = folder / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path, doc


def test_three_commands_build_a_drafter_that_drafts():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        trajectories, tokenizer, val_tasks = _inputs(folder)
        out = folder / "out"
        data = ["--trajectories", trajectories, "--tokenizer", tokenizer, "--stop-token-id", STOP,
                "--append-stop-token"]
        acceptance = _run("acceptance", *data, "--out", out, "--workers", 2)
        gru = _run("gru", *data, "--val-tasks", val_tasks, "--shortlist-extra-ids", 102, 103, "--out", out,
                   *GRU_OPTIONS)
        assert sorted(p.name for p in out.iterdir()) == ["acceptance-rates.npz", "gru-drafter.pt", "gru-training.json",
                                                         "shortlist.json"]
        assert acceptance["tasks"] == 4 and acceptance["episodes"] == 5 and acceptance["responses"] == 15
        assert gru["train"]["responses"] == 12 and gru["validation"]["tasks"] == ["task-3"] and "loss_curve" not in gru
        ids = json.loads((out / "shortlist.json").read_text())["ids"]
        assert {STOP, 102, 103} <= set(ids) and set(ids) <= set(range(104)) and 0 not in ids

        # the same input (lines in another order) and seed: the same acceptance rates and shortlist, byte for
        # byte, and the same weights
        again = folder / "again"
        lines = trajectories.read_text().splitlines(keepends=True)
        data[1] = folder / "reversed.jsonl"
        data[1].write_text("".join(reversed(lines)))
        _run("acceptance", *data, "--out", again)
        _run("gru", *data, "--val-tasks", val_tasks, "--shortlist-extra-ids", 103, 102, "--out", again, *GRU_OPTIONS)
        for name in ("acceptance-rates.npz", "shortlist.json"):
            assert (out / name).read_bytes() == (again / name).read_bytes(), name
        first, second = (torch.load(run / "gru-drafter.pt", weights_only=True)["state_dict"] for run in (out, again))
        assert all(torch.equal(first[name], second[name]) for name in first)

        base, base_doc = _base_config(folder)
        config = folder / "my-drafter.yaml"
        written = _run("config", "--acceptance", out / "acceptance-rates.npz", "--gru", out / "gru-drafter.pt",
                       "--shortlist", out / "shortlist.json", "--base", base, "--model", "example/Agent-Model",
                       "--out", config)
        doc = yaml.safe_load(config.read_text())
        assert config.read_text().startswith("# EchoTree drafter configuration for example/Agent-Model")
        assert doc["name"] == "echotree-agent-model"
        assert doc["target"] == {"model": "example/Agent-Model", "tokenizer_sha256": tokenizer_sha256(tokenizer),
                                 "max_model_len": 32768, "stop_token_ids": [STOP]}        # the base revision is gone
        assert doc["gru"] == {**base_doc["gru"], "enabled": True}
        assert doc["artifacts"] == {
            "acceptance_rates": {"path": str((out / "acceptance-rates.npz").resolve()), "sha256": acceptance["sha256"],
                                 "table_sha256": acceptance["table_sha256"]},
            # the base names its pass costs relative to itself; the new file can live anywhere
            "pass_costs": {"path": str((folder / "costs.json").resolve()),
                           "sha256": base_doc["artifacts"]["pass_costs"]["sha256"]},
            "gru": {"path": str((out / "gru-drafter.pt").resolve()), "sha256": gru["gru"]["sha256"]},
            "shortlist": {"path": str((out / "shortlist.json").resolve()), "sha256": gru["shortlist"]["sha256"]}}
        assert all(doc[key] == base_doc[key] for key in ("version", "draft", "echo", "mix"))
        assert "depth: [1, 2, 3," in config.read_text()                 # number lists stay on one line
        assert written["tokenizer_sha256"] == doc["target"]["tokenizer_sha256"]
        assert (written["acceptance_sha256"], written["gru_sha256"]) == (acceptance["sha256"], gru["gru"]["sha256"])

        # the drafter loads the configuration (every digest is checked) and drafts a full tree
        drafter = Drafter.from_config(config, device="cpu")
        params = CallParams(max_tokens=2048, stop_ids={STOP})
        response = tuple(range(1, 61)) + (STOP,)
        drafter.finish_call(drafter.begin_call("episode", params, prompt_len=100), response)
        call = drafter.begin_call("episode", params, prompt_len=100)
        draft = drafter.propose(call, response[:20])
        assert isinstance(draft, TreeSpec) and draft.n_valid == 16 and draft.tok[0] == response[19]
        first_tokens = [draft.tok[node] for node in range(1, 16) if draft.parent[node] == 0]
        assert response[20] in first_tokens                       # from the earlier response of the episode
        assert set(draft.tok[1:]) <= set(ids) | set(response)     # and from the GRU's shortlist

        # a revision, the stop token ids and a name can be given, and the folder of the output is made
        named = folder / "new" / "named.yaml"
        _run("config", "--acceptance", out / "acceptance-rates.npz", "--gru", out / "gru-drafter.pt", "--shortlist",
             out / "shortlist.json", "--base", base, "--model", "example/Agent-Model", "--revision", "r1",
             "--stop-token-ids", 103, STOP, "--name", "mine", "--out", named)
        doc = yaml.safe_load(named.read_text())
        assert doc["name"] == "mine" and doc["target"] == {
            "model": "example/Agent-Model", "revision": "r1", "tokenizer_sha256": tokenizer_sha256(tokenizer),
            "max_model_len": 32768, "stop_token_ids": [103, STOP]}

        # without a GRU drafter: a configuration for intra-task drafting only
        retrieval = folder / "retrieval-only.yaml"
        written = _run("config", "--acceptance", out / "acceptance-rates.npz", "--base", base, "--model",
                       "example/Agent-Model", "--out", retrieval)
        doc = yaml.safe_load(retrieval.read_text())
        assert doc["gru"]["enabled"] is False and sorted(doc["artifacts"]) == ["acceptance_rates", "pass_costs"]
        assert "gru_sha256" not in written and written["table_sha256"] == acceptance["table_sha256"]
        drafter = Drafter.from_config(retrieval, device="cpu")
        assert drafter.student is None and drafter.use_echo
        raises(SystemExit, _run, "config", "--acceptance", out / "acceptance-rates.npz", "--gru",
               out / "gru-drafter.pt", "--base", base, "--model", "example/Agent-Model", "--out", retrieval)

        # files that the drafter refuses leave nothing behind
        files = dict(acceptance=out / "acceptance-rates.npz", gru=out / "gru-drafter.pt",
                     shortlist=out / "shortlist.json", model="example/Agent-Model")
        other_constants, _ = _base_config(folder, "other-constants.yaml", pool_size=32)
        raises(ValueError, write_drafter_config, base=other_constants, out=folder / "bad.yaml", **files)
        (folder / "unsorted.json").write_text(json.dumps({"ids": [3, 1]}))
        raises(ValueError, write_drafter_config, base=base, out=folder / "bad.yaml",
               **{**files, "shortlist": folder / "unsorted.json"})
        assert not list(folder.glob("bad.yaml*"))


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
