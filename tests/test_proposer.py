"""The proposer: the life of a request inside vLLM, for an engine that verifies one request per pass.

* begin / schedule / propose / flush: every pass offers what the drafter proposes for the request's output so far,
  and flushed responses join the episode's history;
* what is refused: a second open request, a return that differs from the runner's own output, a scheduled request
  that was not named, a reset while a request is open;
* speculative trials: hold, then commit or discard; a cancelled or discarded trial leaves its tokens as the
  episode's recycled draft, which the episode's next request is offered first;
* forgetting one episode, and the bound on the recycled drafts that are kept.

``fakes.ProposerRunner`` stands in for vLLM's model runner; the drafter is the real one, with the acceptance rates
of ``configs/`` and, where a GRU drafter is needed, a tiny random one.
"""
import os
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import echotree_fakes as fakes  # noqa: E402
import echotree.vllm.proposer as proposer_module  # noqa: E402
from echotree.drafter import CallParams, Chain, Drafter, TreeSpec  # noqa: E402
from echotree.drafter.request import SAMPLED_VERIFICATION_ENV  # noqa: E402
from echotree.vllm.engine import DRAFTER_CONFIG_ENV  # noqa: E402
from echotree.vllm.proposer import EchoTreeProposer, model_eos_ids  # noqa: E402

STOP = fakes.STOP
NEVER_DRAFTED = 5                   # a token that neither the synthetic responses nor the tiny GRU's shortlist hold


def next_draft(proposer, runner, request_id, output):
    """What the proposer offers for the request's next pass after ``output``."""
    return proposer.propose(*runner.step([(request_id, list(output))]))[0]


# ---- an episode from begin to flush ---------------------------------------------------------------------------------
def episode_responses(rng):
    """Three responses that share pieces, so that the later ones can be copied from the earlier ones."""
    pieces = [tuple(rng.randrange(1000, 1600) for _ in range(rng.randrange(8, 30))) for _ in range(8)]
    return [sum((rng.choice(pieces) for _ in range(rng.randrange(4, 8))), ()) + (STOP,) for _ in range(3)]


def continuation_top1(spec, rest):
    """The targets of a model that goes on with ``rest``: after a root path that is the start of ``rest``, the
    next token of ``rest``; after any other row, a token that nothing drafts."""
    return [rest[depth] if depth < len(rest) and spec.path_tokens(i) == tuple(rest[:depth]) else NEVER_DRAFTED
            for i, depth in enumerate(spec.depth)]


def test_episode_is_drafted_like_the_drafter():
    rng = random.Random(1)
    responses = episode_responses(rng)
    with tempfile.TemporaryDirectory() as folder:
        path, _ = fakes.tiny_drafter_config(folder)
        proposer, runner = fakes.make_proposer(config=path)
        assert proposer.state() == dict(open_calls=0, pending_identity=False, episodes=0, completed_calls=0,
                                        gru=False, held=0, recycled_drafts=0)
        proposer.attach_student("cpu")              # the GRU drafter joins after the target model has loaded
        proposer.load_model()                       # compiles the retrieval kernels on a drafter of its own
        reference = Drafter.from_config(path)       # the same drafter, driven directly
    assert proposer.state()["gru"] and proposer.state()["episodes"] == 0
    prompt = list(range(40))
    kinds, passes, committed = set(), [], []
    for number, response in enumerate(responses):
        request_id = f"request-{number}"
        limit = len(response) - 6 if number == 2 else 2048          # the last response is cut by max_tokens
        params = fakes.sampling_params(limit)
        fakes.open_request(proposer, runner, request_id, "episode", prompt=prompt, params=params, task="task")
        call = reference.begin_call("episode", CallParams.from_sampling_params(params, {STOP}), prompt_len=40,
                                    task="task")
        done, end = 1, min(len(response), limit)                    # vLLM samples the first token while it prefills
        passes.append(0)
        while done < end:
            tokens = next_draft(proposer, runner, request_id, response[:done])
            draft = reference.propose(call, response[:done])
            rest = response[done:]
            if isinstance(draft, TreeSpec):                         # offered to the runner; its tokens are scheduled
                assert runner.offers == {request_id: draft} and tokens == list(draft.tok[1:])
                fakes.check_tree(draft)
                emitted = fakes.sequential_decode(draft, continuation_top1(draft, rest))[:len(rest)]
                assert emitted == rest[:len(emitted)]               # accepted drafts are the response's own tokens
            else:
                assert not runner.offers and tokens == (list(draft.tokens) if isinstance(draft, Chain) else [])
                accepted = 0                                        # vLLM accepts a chain up to its first mismatch
                while accepted < min(len(tokens), len(rest) - 1) and tokens[accepted] == rest[accepted]:
                    accepted += 1
                emitted = rest[:accepted + 1]
            kinds.add(type(draft).__name__)
            passes[-1] += 1
            done = min(done + len(emitted), end)
        raw = response[:end + 3]                                    # the runner may have verified past the limit
        runner.requests[request_id].output_token_ids = list(raw)
        assert next_draft(proposer, runner, request_id, raw) == []      # the response has ended: nothing to draft
        flushed = proposer.flush(fakes.returned(request_id, response[:end], "length" if number == 2 else "stop",
                                                prompt=prompt))
        assert flushed == dict(completed_calls=number + 1, committed_tokens=end, passes=dict(tree=0))
        proposer.on_finished({request_id})
        del runner.requests[request_id]
        assert reference.finish_call(call, raw) == response[:end]
        committed.append(response[:end])
        assert proposer.drafter.store.replies("episode") == tuple(committed)
    assert {"TreeSpec", "Chain"} <= kinds, kinds                    # trees, and chains near max_tokens
    assert passes[1] < len(responses[1]) / 2, passes                # copied pieces: several tokens per pass
    assert proposer.state() == dict(open_calls=0, pending_identity=False, episodes=1, completed_calls=3, gru=True,
                                    held=0, recycled_drafts=0)


# ---- the contract with the server and with vLLM ---------------------------------------------------------------------
def test_requests_are_checked_against_the_runner():
    proposer, runner = fakes.make_proposer()
    response = [5, 6, 7, 8] * 8 + [STOP]
    with fakes.environment(**{SAMPLED_VERIFICATION_ENV: None}):
        # a sampling request gets no draft, and its response joins the history all the same
        fakes.open_request(proposer, runner, "a", "episode", params=fakes.sampling_params(2048, temperature=0.7))
        assert all(next_draft(proposer, runner, "a", response[:p]) == [] for p in range(1, len(response)))
        assert not runner.offers
    runner.requests["a"].output_token_ids = response
    assert proposer.flush(fakes.returned("a", response))["committed_tokens"] == len(response)
    # the episode's next greedy request is drafted from it
    fakes.open_request(proposer, runner, "b", "episode", params=fakes.sampling_params(2048))
    tokens = next_draft(proposer, runner, "b", response[:4])
    offered = runner.offers["b"]
    assert tokens == list(offered.tok[1:]) and len(offered.accept(response[4:])) > 4
    assert proposer.state()["open_calls"] == 1
    # one request at a time; nothing is forgotten while it is open
    fakes.raises(RuntimeError, proposer.begin, fakes.identity("c", "episode"))
    fakes.raises(RuntimeError, proposer.reset)
    # what the server returns must be the runner's own output up to its stop token
    runner.requests["b"].output_token_ids = [9, STOP, 3]
    fakes.raises(RuntimeError, proposer.flush, fakes.returned("b", [9, STOP, 3]))
    fakes.raises(RuntimeError, proposer.flush, fakes.returned("b", [9, STOP], "length"))
    fakes.raises(ValueError, proposer.flush, fakes.returned("b", [9, STOP], "abort"))
    fakes.raises(ValueError, proposer.flush, fakes.returned("b", [9, STOP], prompt=(1, 2)))
    fakes.raises(ValueError, proposer.flush, fakes.returned("b", []))
    fakes.raises(ValueError, proposer.flush, {**fakes.returned("b", [9, STOP]), "finished": False})
    fakes.raises(ValueError, proposer.flush, fakes.returned("unknown", [9, STOP]))
    assert proposer.flush(fakes.returned("b", [9, STOP]))["committed_tokens"] == 2
    # a request reaches the scheduler only after it was named, with the prompt and max_tokens it was named with
    fakes.raises(ValueError, proposer.begin, dict(request_id="c", episode="episode"))
    fakes.raises(RuntimeError, fakes.schedule, proposer, runner, "unnamed")
    proposer.begin(fakes.identity("c", "episode"))
    fakes.raises(RuntimeError, fakes.schedule, proposer, runner, "c", prompt=(1, 2, 4))
    fakes.raises(RuntimeError, fakes.schedule, proposer, runner, "c", params=fakes.sampling_params(65))
    assert proposer.abort() == 0 and proposer.state()["pending_identity"] is False      # the name is dropped too
    # vLLM may drop a finished request before the server flushes it: its output is kept for the flush
    fakes.open_request(proposer, runner, "d", "episode", output=[4, STOP, 8])
    proposer.on_finished({"d"})
    del runner.requests["d"]
    assert proposer.flush(fakes.returned("d", [4, STOP]))["committed_tokens"] == 2
    # stop strings end a response where vLLM's detokenizer says: it is returned as it is and never joins the history
    fakes.open_request(proposer, runner, "e", "episode", params=fakes.sampling_params(64, stop=["\n"]),
                       output=[4, 4, 4])
    assert next_draft(proposer, runner, "e", [4, 4, 4]) == []
    assert proposer.flush(fakes.returned("e", [4, 4]))["committed_tokens"] == 0
    assert proposer.drafter.store.replies("episode") == (tuple(response), (9, STOP), (4, STOP))
    proposer.reset()
    assert proposer.state() == dict(open_calls=0, pending_identity=False, episodes=0, completed_calls=4,
                                    gru=False, held=0, recycled_drafts=0)


def test_engine_and_drafter_settings_must_agree():
    with fakes.environment(**{DRAFTER_CONFIG_ENV: None}):
        error = fakes.raises(RuntimeError, EchoTreeProposer, fakes.engine_config())
        assert DRAFTER_CONFIG_ENV in str(error)
    fakes.raises(ValueError, fakes.make_proposer, num_speculative_tokens=7)
    fakes.raises(ValueError, fakes.make_proposer, max_model_len=4096)
    with tempfile.TemporaryDirectory() as folder:
        import yaml
        _, doc = fakes.tiny_drafter_config(folder)
        doc["target"]["max_model_len"] = 4096
        (Path(folder) / "other.yaml").write_text(yaml.safe_dump(doc))
        fakes.raises(ValueError, fakes.make_proposer, config=Path(folder) / "other.yaml")
    proposer, _ = fakes.make_proposer()
    assert proposer.eos_ids == {STOP} and not proposer.batch
    fakes.raises(RuntimeError, proposer.bind_runner, SimpleNamespace(use_async_scheduling=True))
    assert model_eos_ids(SimpleNamespace()) == set() and model_eos_ids(SimpleNamespace(eos_token_id=7)) == {7}
    assert model_eos_ids(SimpleNamespace(eos_token_id=[7, 8])) == {7, 8}


# ---- speculative trials and recycled drafts -------------------------------------------------------------------------
def test_trials_are_held_then_committed_or_discarded():
    proposer, runner = fakes.make_proposer()
    long = fakes.sampling_params(2048)
    first = [11, 12, 13, 14] * 6 + [STOP]

    def open_request(request_id, output, episode="e"):
        fakes.open_request(proposer, runner, request_id, episode, params=long, output=output)

    # 1. a finished trial is held; committed, it counts exactly like a flushed response
    open_request("a", first)
    assert proposer.hold(fakes.returned("a", first)) == dict(held_tokens=len(first), passes=dict(tree=0))
    state = proposer.state()
    assert (state["held"], state["open_calls"], state["completed_calls"]) == (1, 0, 0)
    assert proposer.drafter.store.replies("e") == ()
    fakes.raises(RuntimeError, proposer.begin, fakes.identity("b", "e"))        # the episode waits for its trial
    fakes.raises(RuntimeError, proposer.reset)
    fakes.raises(ValueError, proposer.commit, "unknown")
    assert proposer.commit("a") == dict(completed_calls=1, committed_tokens=len(first))
    assert proposer.drafter.store.replies("e") == (tuple(first),) and proposer.resume == {} and not proposer.held
    proposer.on_finished({"a"})
    del runner.requests["a"]

    # 2. discarded, it joins nothing and leaves its response as the episode's recycled draft
    second = [21, 22, 23] * 7 + [STOP, 99]
    open_request("b", second)
    proposer.hold(fakes.returned("b", second[:-1]))
    assert proposer.discard("b") == dict(kept_tokens=len(second) - 1)
    assert proposer.drafter.store.replies("e") == (tuple(first),) and proposer.completed_calls == 1
    assert proposer.resume == {"e": tuple(second[:-1])} and proposer.state()["recycled_drafts"] == 1
    fakes.raises(ValueError, proposer.discard, "b")
    del runner.requests["b"]

    # 3. the episode's next request takes the draft: 15 tokens per pass while its output follows the draft
    open_request("c", [])
    assert proposer.resume == {} and proposer.calls["c"][1].resume == tuple(second[:-1])
    assert next_draft(proposer, runner, "c", second[:1]) == second[1:16]
    assert next_draft(proposer, runner, "c", second[:17]) == second[17:22] and not runner.offers     # up to the stop
    differs = second[:5] + [11, 12]
    tokens = next_draft(proposer, runner, "c", differs)             # the first difference: drafted from history again
    assert list(runner.offers) == ["c"] and tokens[:2] == [13, 14] and proposer.calls["c"][1].resume_checked == -1

    # 4. a trial cancelled while it runs leaves its output so far; an ordinary abort leaves nothing
    assert proposer.abort("c", keep=True) == len(differs) and proposer.resume == {"e": tuple(differs)}
    del runner.requests["c"]
    open_request("d", [5, 6])
    assert proposer.calls["d"][1].resume == tuple(differs) and proposer.resume == {}
    assert proposer.abort("d") == 0 and proposer.resume == {} and proposer.state()["open_calls"] == 0
    del runner.requests["d"]
    # a trial takes the draft of the one before it; cancelled without output, it leaves none; other episodes keep theirs
    open_request("e1", [7, 8], episode="another")
    assert proposer.abort("e1", keep=True) == 2
    open_request("f", [9])
    proposer.abort("f", keep=True)
    open_request("g", [])
    assert proposer.calls["g"][1].resume == (9,)
    assert proposer.abort("g", keep=True) == 0 and proposer.resume == {"another": (7, 8)}

    # 5. a held response can also be dropped without a trace; a reset drops every recycled draft
    open_request("h", first)
    proposer.hold(fakes.returned("h", first))
    assert proposer.discard("h", keep=False) == dict(kept_tokens=0) and "e" not in proposer.resume
    assert proposer.drafter.store.replies("e") == (tuple(first),) and proposer.completed_calls == 1
    proposer.reset()
    assert proposer.resume == {} and proposer.state() == dict(
        open_calls=0, pending_identity=False, episodes=0, completed_calls=1, gru=False, held=0, recycled_drafts=0)


def test_recycled_draft_of_a_request_that_is_never_drafted_is_not_kept():
    proposer, runner = fakes.make_proposer()
    with fakes.environment(**{SAMPLED_VERIFICATION_ENV: None}):
        fakes.open_request(proposer, runner, "a", "e", params=fakes.sampling_params(64, temperature=0.7), output=[7, 8])
        assert proposer.abort("a", keep=True) == 0 and proposer.resume == {}


def test_number_of_recycled_drafts_is_bounded():
    proposer, runner = fakes.make_proposer()
    saved = proposer_module.MAX_RECYCLED_DRAFTS
    proposer_module.MAX_RECYCLED_DRAFTS = 2
    try:
        for number, episode in enumerate(("first", "second", "third", "second")):
            fakes.open_request(proposer, runner, f"request-{number}", episode, output=[40 + number])
            assert proposer.abort(f"request-{number}", keep=True) == 1
        assert proposer.resume == {"third": (42,), "second": (43,)}     # the first went; "second" has its newer draft
        assert list(proposer.resume) == ["third", "second"]
    finally:
        proposer_module.MAX_RECYCLED_DRAFTS = saved


def test_forget_drops_one_episode():
    proposer, runner = fakes.make_proposer()
    for number, episode in enumerate(("kept", "dropped")):
        request_id = f"request-{number}"
        fakes.open_request(proposer, runner, request_id, episode, output=[30 + number, STOP])
        proposer.flush(fakes.returned(request_id, [30 + number, STOP]))
        fakes.open_request(proposer, runner, f"trial-{number}", episode, output=[50 + number])
        proposer.abort(f"trial-{number}", keep=True)
    assert proposer.state()["episodes"] == 2 and set(proposer.resume) == {"kept", "dropped"}
    fakes.open_request(proposer, runner, "open", "kept")
    fakes.raises(RuntimeError, proposer.forget, "kept")             # an episode with an open request stays
    proposer.forget("dropped")
    proposer.forget("unknown")
    assert proposer.drafter.store.replies("dropped") == () and proposer.drafter.store.replies("kept") == ((30, STOP),)
    assert "dropped" not in proposer.resume and proposer.state()["episodes"] == 1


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
