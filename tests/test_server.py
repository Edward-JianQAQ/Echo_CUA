"""The server's request lifecycle and HTTP surface, on a stand-in for the vLLM engine (CPU, no model).

The stand-in engine produces one token per step for every running request and records the worker calls the
server makes, so the tests can check the order of ``begin`` / ``flush`` / ``hold`` / ``commit`` / ``discard`` /
``abort`` / ``forget`` for plain requests, speculative trials, cancels and batches.
"""
import collections
import http.client
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.environ.get("ECHOTREE_ROOT", str(Path(__file__).resolve().parents[1])))

from echotree.server import app as http_app  # noqa: E402
from echotree.server.engine import EchoTreeEngine, Job, RequestError, ServingError  # noqa: E402


class FakeLLM:
    """What the server uses of ``vllm.LLM``: ``_add_request``, ``llm_engine.step`` / ``abort_request`` and the
    worker RPCs. A request with ``max_tokens = n`` finishes after ``n`` steps (one token per step)."""

    def __init__(self, max_num_seqs=1):
        self.max_num_seqs = max_num_seqs
        self.requests = collections.OrderedDict()       # external id -> state
        self.rpcs = []                                  # (name, key facts) in call order
        self.count = 0
        self.input_processor = SimpleNamespace(assign_request_id=self._assign)
        self.llm_engine = SimpleNamespace(step=self.step, abort_request=self.abort_request,
                                          has_unfinished_requests=lambda: bool(self.requests),
                                          input_processor=self.input_processor,
                                          model_executor=SimpleNamespace(collective_rpc=self.collective_rpc),
                                          engine_core=SimpleNamespace(shutdown=lambda: None))
        self.held, self.open = {}, {}
        self.llm_engine.reset_encoder_cache = lambda: self.rpcs.append(("reset_encoder_cache",))

    def reset_prefix_cache(self):
        self.rpcs.append(("reset_prefix_cache",))
        return True

    def reset_mm_cache(self):
        self.rpcs.append(("reset_mm_cache",))

    def _assign(self, request):
        self.count += 1
        request.external_req_id = f"x{self.count}"
        request.request_id = f"x{self.count}-internal"

    def _resolve_mm_lora(self, prompt, lora):
        return lora

    def _add_request(self, prompt, params, lora_request=None):
        if len(prompt["prompt_token_ids"]) > 100:
            raise ValueError("the prompt is longer than the context")
        request = SimpleNamespace(prompt_token_ids=list(prompt["prompt_token_ids"]), sampling_params=params,
                                  external_req_id=None, request_id=None)
        self.llm_engine.input_processor.assign_request_id(request)
        if len(prompt["prompt_token_ids"]) == 77:
            raise ValueError("refused after it was named")
        self.requests[request.external_req_id] = dict(prompt=request.prompt_token_ids, out=[], cap=params.max_tokens,
                                                      internal=request.request_id)
        return request.request_id

    def step(self):
        running = list(self.requests.items())[:self.max_num_seqs]
        outputs = []
        for external, state in running:
            state["out"].append(1000 + len(state["out"]))
            if len(state["out"]) >= state["cap"]:
                del self.requests[external]
                completion = SimpleNamespace(token_ids=list(state["out"]), text="t" * len(state["out"]),
                                             finish_reason="length", stop_reason=None)
                outputs.append(SimpleNamespace(request_id=external, finished=True, outputs=[completion],
                                               prompt_token_ids=list(state["prompt"]), num_cached_tokens=0,
                                               metrics=None))
        return outputs

    def abort_request(self, external_ids, internal=False):
        for external in external_ids:
            state = self.requests.pop(external, None)
            if state is not None:
                self.open[state["internal"]]["aborted_with"] = len(state["out"])

    def collective_rpc(self, name, args=()):
        verb = name.removeprefix("echotree_")
        if verb == "begin":
            (identity,) = args
            self.open[identity["request_id"]] = dict(episode=identity["episode"])
            self.rpcs.append(("begin", identity["episode"]))
            return [None]
        if verb in ("flush", "hold"):
            (returned,) = args
            episode = self.open.pop(returned["request_id"])["episode"]
            self.rpcs.append((verb, episode))
            if verb == "hold":
                self.held[returned["request_id"]] = episode
                return [dict(held_tokens=len(returned["token_ids"]), passes=dict(tree=1))]
            return [dict(completed_calls=1, committed_tokens=len(returned["token_ids"]), passes=dict(tree=1, plain=1))]
        if verb in ("commit", "discard"):
            self.rpcs.append((verb, self.held.pop(args[0])))
            return [dict()]
        if verb == "abort":
            request_id, keep = args
            state = self.open.pop(request_id)
            self.rpcs.append(("abort", state["episode"], keep))
            return [state.get("aborted_with", 0) if keep else 0]
        if verb == "forget":
            self.rpcs.append(("forget", args[0]))
            return [None]
        if verb == "reset":
            self.rpcs.append(("reset",))
            return [None]
        if verb == "state":
            return [dict(open_calls=len(self.open), episodes=0, pending_identity=False, held=len(self.held))]
        raise AssertionError(name)


def make_engine(max_num_seqs=1):
    """An ``EchoTreeEngine`` on the stand-in (no model is loaded, no warm-up runs)."""
    import itertools
    engine = object.__new__(EchoTreeEngine)
    engine.llm = FakeLLM(max_num_seqs)
    engine.max_num_seqs = max_num_seqs
    engine.model_path, engine.max_model_len = "fake/model", 32768
    engine._lock, engine._queue, engine._cancel_requests = threading.Lock(), collections.deque(), []
    engine._wake, engine._one_off = threading.Event(), itertools.count(1)
    engine.current, engine.active, engine.held = None, {}, {}
    engine.cancelled, engine.fatal, engine.served = collections.OrderedDict(), None, 0
    engine._hook_request_ids(engine.llm.llm_engine.input_processor)

    def render(body):
        if body.get("stream"):
            raise RequestError("no streaming")
        prompt = list(range(body.get("prompt_len", 5)))
        return dict(prompt_token_ids=prompt), SimpleNamespace(max_tokens=body.get("max_tokens", 3), temperature=0)
    engine.render = render
    return engine


def pump(engine, limit=1000):
    """Run the engine loop on this thread until nothing is queued or active."""
    for _ in range(limit):
        engine._withdraw()
        engine._admit()
        if engine.active:
            engine._step()
        elif not engine._queue and not engine._cancel_requests:
            return
    raise AssertionError("the engine loop did not settle")


def test_plain_request_is_flushed_to_its_episode():
    engine = make_engine()
    job = engine.submit(dict(max_tokens=4), episode="a")
    pump(engine)
    assert job.wait(0) and job.error is None
    assert job.result["token_ids"] == [1000, 1001, 1002, 1003] and not job.result["held"]
    assert job.result["stats"]["decode_passes"] == 2 and job.result["stats"]["tree_passes"] == 1
    assert engine.llm.rpcs == [("begin", "episode/a"), ("flush", "episode/a")]
    assert engine.served == 1 and not engine.active


def test_request_without_an_episode_is_forgotten():
    engine = make_engine()
    first, second = engine.submit(dict()), engine.submit(dict())
    pump(engine)
    assert first.error is None and second.error is None
    assert engine.llm.rpcs == [("begin", "one-off/1"), ("flush", "one-off/1"), ("forget", "one-off/1"),
                               ("begin", "one-off/2"), ("flush", "one-off/2"), ("forget", "one-off/2")]


def test_batch_one_engine_runs_one_request_at_a_time():
    engine = make_engine(max_num_seqs=1)
    jobs = [engine.submit(dict(max_tokens=2), episode=name) for name in "abc"]
    pump(engine)
    assert all(job.error is None for job in jobs)
    assert [name for name, *_ in engine.llm.rpcs] == ["begin", "flush"] * 3
    assert [episode for _, episode in engine.llm.rpcs] == ["episode/a"] * 2 + ["episode/b"] * 2 + ["episode/c"] * 2


def test_batched_engine_runs_requests_together():
    engine = make_engine(max_num_seqs=4)
    jobs = [engine.submit(dict(max_tokens=n), episode=name) for name, n in (("a", 3), ("b", 1), ("c", 2))]
    engine._admit()
    assert len(engine.active) == 3                       # all three are in the engine before any finishes
    pump(engine)
    assert [len(job.result["token_ids"]) for job in jobs] == [3, 1, 2]
    assert [r for r in engine.llm.rpcs if r[0] == "begin"] == [("begin", f"episode/{n}") for n in "abc"]
    assert [r for r in engine.llm.rpcs if r[0] == "flush"] == [("flush", f"episode/{n}") for n in "bca"]


def test_kept_trial_is_committed_when_the_next_request_of_the_episode_arrives():
    engine = make_engine()
    trial = engine.submit(dict(max_tokens=2), episode="a", speculative="tok1")
    pump(engine)
    assert trial.result["held"] and engine.held == {"episode/a": dict(token="tok1", request_id="x1-internal")}
    other = engine.submit(dict(max_tokens=1), episode="b")      # another episode does not settle it
    pump(engine)
    assert other.error is None and "episode/a" in engine.held
    following = engine.submit(dict(max_tokens=1), episode="a")
    pump(engine)
    assert following.error is None and not engine.held
    assert engine.llm.rpcs == [("begin", "episode/a"), ("hold", "episode/a"),
                               ("begin", "episode/b"), ("flush", "episode/b"),
                               ("commit", "episode/a"), ("begin", "episode/a"), ("flush", "episode/a")]


def test_trial_cancelled_while_it_runs_is_aborted_and_recycled():
    engine = make_engine()
    trial = engine.submit(dict(max_tokens=50), episode="a", speculative="tok1")
    engine._admit()
    engine._step()
    engine._step()
    engine.cancel("tok1")
    pump(engine)
    assert trial.result == dict(cancelled=True, speculative="tok1", kept_tokens=2)
    assert engine.llm.rpcs == [("begin", "episode/a"), ("abort", "episode/a", True)]
    assert not engine.active and not engine.llm.requests


def test_trial_cancelled_after_it_finished_is_recycled_not_committed():
    engine = make_engine()
    trial = engine.submit(dict(max_tokens=2), episode="a", speculative="tok1")
    pump(engine)
    assert trial.result["held"]
    engine.cancel("tok1")
    pump(engine)
    assert not engine.held
    following = engine.submit(dict(max_tokens=1), episode="a")
    pump(engine)
    assert following.error is None
    assert engine.llm.rpcs == [("begin", "episode/a"), ("hold", "episode/a"), ("discard", "episode/a"),
                               ("begin", "episode/a"), ("flush", "episode/a")]


def test_trial_cancelled_before_it_starts_never_runs():
    engine = make_engine()
    running = engine.submit(dict(max_tokens=3), episode="b")
    trial = engine.submit(dict(max_tokens=3), episode="a", speculative="tok1")    # waits behind the running request
    engine._admit()
    engine.cancel("tok1")
    pump(engine)
    assert running.error is None and trial.result == dict(cancelled=True, speculative="tok1", kept_tokens=0)
    assert engine.llm.rpcs == [("begin", "episode/b"), ("flush", "episode/b")]


def test_cancel_in_a_batch_leaves_the_other_requests_running():
    engine = make_engine(max_num_seqs=4)
    plain = engine.submit(dict(max_tokens=5), episode="b")
    trial = engine.submit(dict(max_tokens=50), episode="a", speculative="tok1")
    engine._admit()
    engine._step()
    engine.cancel("tok1")
    pump(engine)
    assert trial.result["cancelled"] and trial.result["kept_tokens"] == 1
    assert plain.error is None and len(plain.result["token_ids"]) == 5


def test_cancel_sent_before_the_next_request_is_acted_on_first():
    """A client cancels a finished trial and then sends the next one. Both can arrive between two engine steps;
    the held response is still recycled, not committed."""
    engine = make_engine()
    engine.submit(dict(max_tokens=2), episode="a", speculative="tok1")
    pump(engine)
    engine.cancel("tok1")
    following = engine.submit(dict(max_tokens=1), episode="a", speculative="tok2")
    engine._admit()                                             # the request is admitted before the next cancel sweep
    pump(engine)
    assert following.result["held"]
    assert [name for name, *_ in engine.llm.rpcs] == ["begin", "hold", "discard", "begin", "hold"]


def test_request_refused_after_it_was_named_is_taken_back():
    engine = make_engine()
    refused = engine.submit(dict(prompt_len=77), episode="a")
    fine = engine.submit(dict(max_tokens=1), episode="a")
    pump(engine)
    assert isinstance(refused.error, RequestError) and fine.error is None
    assert engine.llm.rpcs == [("begin", "episode/a"), ("abort", "episode/a", False),
                               ("begin", "episode/a"), ("flush", "episode/a")]
    assert not engine.llm.open and not engine.active


def test_rendering_failures_belong_to_the_request():
    engine = make_engine()
    render = engine.render

    def failing(body):
        if body.get("broken_image"):
            raise OSError("cannot identify image file")
        return render(body)
    engine.render = failing
    broken = engine.submit(dict(broken_image=True), episode="a")
    fine = engine.submit(dict(max_tokens=1), episode="a")
    pump(engine)
    assert isinstance(broken.error, RequestError) and "cannot identify image file" in str(broken.error)
    assert fine.error is None and engine.fatal is None


def test_held_trials_are_bounded():
    engine = make_engine()
    engine.MAX_HELD = 2
    for name in "abc":
        engine.submit(dict(max_tokens=1), episode=name, speculative="tok-" + name)
    pump(engine)
    assert list(engine.held) == ["episode/b", "episode/c"]      # the oldest was committed
    assert engine.llm.rpcs[-1] == ("commit", "episode/a")


def test_forget_settles_the_held_trial_and_drops_the_episode():
    engine = make_engine()
    engine.submit(dict(max_tokens=1), episode="a", speculative="tok1")
    pump(engine)
    done = engine.call(lambda: engine.forget("a"))
    pump(engine)
    assert done.result == dict(forgotten="a") and not engine.held
    assert engine.llm.rpcs[-2:] == [("commit", "episode/a"), ("forget", "episode/a")]
    running = engine.submit(dict(max_tokens=5), episode="b")
    engine._admit()
    refused = engine.call(lambda: engine.forget("b"))
    pump(engine)
    assert isinstance(refused.error, RequestError) and running.error is None


def test_failing_control_call_stops_the_engine():
    engine = make_engine()
    job = engine.call(lambda: 1 / 0)
    try:
        engine.serve(threading.Event())
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("serve returned")
    assert isinstance(job.error, ServingError) and engine.fatal.startswith("ZeroDivisionError")


def test_refused_requests_do_not_touch_the_engine():
    engine = make_engine()
    streaming = engine.submit(dict(stream=True), episode="a")
    too_long = engine.submit(dict(prompt_len=500), episode="a")
    no_episode = engine.submit(dict(), speculative="tok1")
    fine = engine.submit(dict(max_tokens=1), episode="a")
    pump(engine)
    assert all(isinstance(job.error, RequestError) for job in (streaming, too_long, no_episode))
    assert fine.error is None and engine.llm.rpcs == [("begin", "episode/a"), ("flush", "episode/a")]


def test_control_calls_run_between_steps():
    engine = make_engine()
    running = engine.submit(dict(max_tokens=3), episode="a")
    engine._admit()
    state = engine.call(engine.state)
    pump(engine)
    assert running.error is None
    assert state.result["active"] == 1 and state.result["max_num_seqs"] == 1 and state.result["drafter"]["open_calls"] == 1


def test_engine_failure_fails_what_is_pending():
    engine = make_engine()
    job = engine.submit(dict(max_tokens=3), episode="a")
    engine._admit()
    engine.llm.llm_engine.step = lambda: (_ for _ in ()).throw(RuntimeError("device lost"))
    try:
        engine.serve(threading.Event())
    except RuntimeError as exc:
        assert "device lost" in str(exc)
    else:
        raise AssertionError("serve returned")
    assert isinstance(job.error, ServingError) and engine.fatal == "RuntimeError: device lost"
    late = engine.submit(dict(), episode="a")
    assert isinstance(late.error, ServingError)


def test_close_settles_held_trials_and_drops_running_requests():
    engine = make_engine(max_num_seqs=2)
    trial = engine.submit(dict(max_tokens=1), episode="a", speculative="tok1")
    pump(engine)
    running = engine.submit(dict(max_tokens=50), episode="b")
    engine._admit()
    llm = engine.llm
    engine.close()
    assert trial.result["held"] and isinstance(running.error, ServingError) and engine.llm is None
    assert llm.rpcs[-2:] == [("abort", "episode/b", False), ("commit", "episode/a")]


# ---- the HTTP surface ---------------------------------------------------------------------------------------------
class Serving:
    """An engine on its own thread behind a real HTTP listener on 127.0.0.1."""

    def __init__(self, max_num_seqs=1, api_key=None, log_dir=None):
        self.engine = make_engine(max_num_seqs)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.engine.serve, args=(self.stop,), daemon=True)
        self.thread.start()
        self.app = http_app.App(self.engine, model_name="fake", api_key=api_key, log_dir=log_dir)
        self.servers, where = http_app.start(self.app, host="127.0.0.1", port=0)
        self.port = int(where["url"].rsplit(":", 1)[1])

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            data = None if body is None else json.dumps(body)
            connection.request(method, path, body=data, headers=dict(headers or {}))
            response = connection.getresponse()
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
        finally:
            connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(10)
        http_app.stop(self.servers)


def test_http_chat_models_state_and_health():
    with Serving() as s:
        assert s.request("GET", "/health") == (200, None)
        status, models = s.request("GET", "/v1/models")
        assert status == 200 and models["data"][0]["id"] == "fake" and models["data"][0]["max_model_len"] == 32768
        status, doc = s.request("POST", "/v1/chat/completions", dict(max_tokens=3, return_token_ids=True),
                                {"X-EchoTree-Episode": "run-1"})
        assert status == 200 and doc["object"] == "chat.completion"
        assert doc["choices"][0]["message"]["content"] == "ttt" and doc["choices"][0]["token_ids"] == [1000, 1001, 1002]
        assert doc["usage"] == dict(prompt_tokens=5, total_tokens=8, completion_tokens=3, prompt_tokens_details=None)
        assert doc["echotree"]["episode"] == "run-1" and doc["echotree"]["decode_passes"] == 2
        status, state = s.request("GET", "/v1/echotree/state")
        assert status == 200 and state["served"] == 1 and state["active"] == 0
        assert s.request("GET", "/nowhere")[0] == 404


def test_http_trial_cancel_round_trip():
    with Serving() as s:
        out = {}

        def trial():
            out["reply"] = s.request("POST", "/v1/chat/completions", dict(max_tokens=10 ** 9),
                                     {"X-EchoTree-Episode": "run-1", "X-EchoTree-Speculative": "tok-1"})
        thread = threading.Thread(target=trial)
        thread.start()
        while not s.engine.active:
            pass
        assert s.request("POST", "/v1/echotree/cancel", dict(speculative="tok-1")) == (200, dict(cancelled="tok-1"))
        thread.join(30)
        status, doc = out["reply"]
        assert status == 200 and doc["cancelled"] is True and doc["speculative"] == "tok-1" and doc["kept_tokens"] >= 0
        status, doc = s.request("POST", "/v1/chat/completions", dict(max_tokens=2), {"X-EchoTree-Episode": "run-1"})
        assert status == 200 and doc["usage"]["completion_tokens"] == 2


def test_http_reset_clears_episodes_and_caches():
    with Serving() as s:
        s.request("POST", "/v1/chat/completions", dict(max_tokens=1), {"X-EchoTree-Episode": "run-1",
                                                                       "X-EchoTree-Speculative": "tok-1"})
        assert s.request("POST", "/v1/echotree/reset") == (200, dict(reset=True))
        assert s.engine.llm.rpcs[-5:] == [("commit", "episode/run-1"), ("reset",), ("reset_prefix_cache",),
                                          ("reset_encoder_cache",), ("reset_mm_cache",)]
        assert not s.engine.held


def test_http_forget():
    with Serving() as s:
        s.request("POST", "/v1/chat/completions", dict(max_tokens=1), {"X-EchoTree-Episode": "run-1"})
        assert s.request("POST", "/v1/echotree/forget", dict(episode="run-1")) == (200, dict(forgotten="run-1"))
        assert s.engine.llm.rpcs[-1] == ("forget", "episode/run-1")
        assert s.request("POST", "/v1/echotree/forget", dict(episode="bad id"))[0] == 400
        assert s.request("POST", "/v1/echotree/forget", dict())[0] == 400


def test_reset_is_refused_while_a_request_runs():
    engine = make_engine()
    running = engine.submit(dict(max_tokens=3), episode="a")
    engine._admit()
    refused = engine.call(engine.reset)
    pump(engine)
    assert isinstance(refused.error, RequestError) and running.error is None


def test_http_refusals():
    with Serving() as s:
        assert s.request("POST", "/v1/chat/completions", dict(stream=True))[0] == 400
        assert s.request("POST", "/v1/chat/completions", dict(), {"X-EchoTree-Episode": "bad id"})[0] == 400
        assert s.request("POST", "/v1/chat/completions", dict(), {"X-EchoTree-Speculative": "tok"})[0] == 400
        assert s.request("POST", "/v1/echotree/cancel", dict(speculative="bad token"))[0] == 400
        assert s.request("POST", "/v1/chat/completions", [1, 2])[0] == 400
        # a length that is not a number is refused, and the connection is closed instead of reused
        connection = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
        connection.putrequest("POST", "/v1/echotree/cancel")
        connection.putheader("Content-Length", "many")
        connection.endheaders()
        response = connection.getresponse()
        assert response.status == 400 and response.getheader("Connection") == "close"
        connection.close()
        # a body sent with reset is read and dropped: the next request on the same connection is served
        connection = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
        for _ in range(2):
            connection.request("POST", "/v1/echotree/reset", body="{}")
            response = connection.getresponse()
            assert (response.status, json.loads(response.read())) == (200, dict(reset=True))
        connection.close()


def test_http_api_key_guards_v1_paths_only():
    with Serving(api_key="secret") as s:
        assert s.request("GET", "/health")[0] == 200
        assert s.request("GET", "/v1/models")[0] == 401
        assert s.request("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})[0] == 401
        assert s.request("GET", "/v1/models", headers={"Authorization": "Bearer s\u00e9cret"})[0] == 401
        assert s.request("GET", "/v1/models", headers={"Authorization": "Bearer secret"})[0] == 200


def test_http_concurrent_requests_on_a_batched_engine():
    with Serving(max_num_seqs=4) as s:
        replies = [None] * 6

        def one(i):
            replies[i] = s.request("POST", "/v1/chat/completions", dict(max_tokens=3 + i),
                                   {"X-EchoTree-Episode": f"run-{i}"})
        threads = [threading.Thread(target=one, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert [status for status, _ in replies] == [200] * 6
        assert [doc["usage"]["completion_tokens"] for _, doc in replies] == [3, 4, 5, 6, 7, 8]


def test_call_log_has_one_line_per_call():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        with Serving(log_dir=folder) as s:
            s.request("POST", "/v1/chat/completions", dict(max_tokens=2), {"X-EchoTree-Episode": "run-1"})
            s.request("POST", "/v1/chat/completions", dict(max_tokens=1))
        rows = [json.loads(line) for line in (Path(folder) / "calls.jsonl").read_text().splitlines()]
        assert [row["episode"] for row in rows] == ["run-1", None]
        assert [row["completion_tokens"] for row in rows] == [2, 1] and all("decode_passes" in row for row in rows)


def test_job_wait_times_out_until_finished():
    job = Job(dict())
    assert job.wait(0.01) is False
    job.finish(result=dict(ok=True))
    assert job.wait(0) is True and job.result == dict(ok=True)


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
