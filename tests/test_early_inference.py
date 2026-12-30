"""Speculative early inference and context prefill (``echowait.early_inference``) against a fake model.

Run: ``python tests/test_early_inference.py`` or ``pytest tests/test_early_inference.py``.
"""
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echowait import EPISODE_HEADER, SPECULATIVE_HEADER, EarlyInference, new_episode_id, prefill_body  # noqa: E402

EPISODE = "run-1/task-03"


class Model:
    """A serial model server behind the client interface: one request at a time; a trial finishes
    when the test releases its frame, or returns cancelled."""

    def __init__(self, broken=()):
        self.lock, self.log, self.headers, self.cancelled, self.release = threading.Lock(), [], [], [], {}
        self.broken = set(broken)                   # frames whose request raises

    def chat(self, body, headers):
        token, frame = headers.get(SPECULATIVE_HEADER), body["frame"]
        with self.lock:
            self.headers.append(dict(headers))
            self.log.append(("start", frame, token is not None))
            if frame in self.broken:
                raise ConnectionError("connection refused")
            if token is not None:
                gate = self.release.setdefault(frame, threading.Event())
                while not gate.wait(0.005):
                    if token in self.cancelled:
                        self.log.append(("cancelled", frame))
                        return 200, dict(cancelled=True, speculative=token, kept_tokens=7)
            self.log.append(("done", frame))
            return 200, dict(choices=[dict(message=dict(content="reply on " + frame), finish_reason="stop")],
                             usage=dict(prompt_tokens=10))

    def cancel(self, token):
        self.cancelled.append(token)

    def forget(self, episode_id):
        self.forgotten = getattr(self, "forgotten", []) + [episode_id]
        if getattr(self, "forget_fails", False):
            raise ConnectionError("connection refused")

    def let_finish(self, frame):
        self.release.setdefault(frame, threading.Event()).set()


def body(frame):
    return dict(model="m", frame=frame)


def content(reply):
    return reply["choices"][0]["message"]["content"]


def test_prefill_body():
    system, user = dict(role="system", content="s"), dict(role="user", content="u")
    assistant = dict(role="assistant", content="a")
    assert prefill_body(dict(model="m", messages=[system, user])) is None            # a first call: nothing to prefill
    assert prefill_body(dict(model="m", messages=[system, user, assistant])) is None
    payload = dict(model="m", messages=[system, user, assistant, user], max_tokens=2048, top_p=0.9, temperature=0)
    assert prefill_body(payload) == dict(model="m", messages=[system, user, assistant], max_tokens=1, temperature=0,
                                         top_p=0.9)
    assert len(payload["messages"]) == 4                                           # the payload itself is not changed
    assert "top_p" not in prefill_body(dict(model="m", messages=[system, user, assistant, user]))


def test_kept_replaced_and_direct():
    model, rows = Model(), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    # kept: the released screenshot is the candidate's; no second request
    assert early.candidate(body("A"), "sha-A") is True and early.candidate(body("A"), "sha-A") is False
    model.let_finish("A")
    status, reply, info = early.reply(body("A"))
    assert status == 200 and content(reply) == "reply on A" and info["source"] == "trial"
    assert info["head_start_s"] >= 0 and model.log == [("start", "A", True), ("done", "A")]
    # replaced: a later capture has other bytes; the first trial is cancelled, the second one is kept
    del model.log[:]
    early.candidate(body("B1"), "sha-B1")
    time.sleep(0.02)
    early.candidate(body("B2"), "sha-B2")
    model.let_finish("B2")
    status, reply, info = early.reply(body("B2"))
    assert content(reply) == "reply on B2" and info["source"] == "trial"
    assert model.log == [("start", "B1", True), ("cancelled", "B1"), ("start", "B2", True), ("done", "B2")]
    # other body: the step asks for a request nobody speculated on; cancel, then send it directly
    del model.log[:]
    early.candidate(body("C1"), "sha-C1")
    time.sleep(0.02)
    status, reply, info = early.reply(body("C2"))
    assert content(reply) == "reply on C2" and info["source"] == "direct"
    assert model.log == [("start", "C1", True), ("cancelled", "C1"), ("start", "C2", False), ("done", "C2")]
    # no candidate at all: a plain request
    status, reply, info = early.reply(body("D"))
    assert info == dict(source="direct", head_start_s=0.0, waited_s=info["waited_s"]) and model.log[-1] == ("done", "D")
    # finished before the cancellation arrived: it still counts as replaced
    model.let_finish("E1")
    early.candidate(body("E1"), "sha-E1")
    time.sleep(0.05)
    early.candidate(body("E2"), "sha-E2")
    early.close()                                                           # the task ends with a trial still open
    trials = [r for r in rows if r["kind"] == "trial"]
    assert [r["outcome"] for r in trials] == ["kept", "replaced", "kept", "other_body", "replaced", "episode_end"]
    assert trials[1]["kept_tokens"] == 7 and trials[1]["finished_before_cancel"] is False
    assert trials[4]["finished_before_cancel"] is True and trials[4]["key"] == "sha-E1"
    common = {"kind", "outcome", "key", "token", "tag", "seconds"}
    assert set(trials[0]) == common | {"head_start_s"}
    assert set(trials[1]) == common | {"finished_before_cancel", "kept_tokens"}
    assert early.counts == dict(prefills=0, trials=6, kept=2, replaced=2, other_body=1, episode_end=1, direct=2)
    assert early.trial is None


def test_headers_follow_the_server_contract():
    model = Model()
    early = EarlyInference(model, EPISODE)
    early.prefill(dict(model="m", frame="prefix", max_tokens=1))
    early.close()                                                           # waits for the prefill
    early.candidate(body("A"), "sha-A")
    early.candidate(body("B"), "sha-B")
    model.let_finish("B")
    early.reply(body("B"))
    early.reply(body("C"))
    prefill, trial_a, trial_b, direct = model.headers
    assert prefill == {}                                                    # stays out of the episode's history
    assert set(trial_a) == set(trial_b) == {EPISODE_HEADER, SPECULATIVE_HEADER}
    assert trial_a[EPISODE_HEADER] == trial_b[EPISODE_HEADER] == EPISODE and direct == {EPISODE_HEADER: EPISODE}
    tokens = [trial_a[SPECULATIVE_HEADER], trial_b[SPECULATIVE_HEADER]]
    assert all(re.fullmatch(r"[0-9a-f]{32}", token) for token in tokens) and tokens[0] != tokens[1]
    assert model.cancelled == [tokens[0]]                                   # only the replaced trial
    assert (EPISODE_HEADER, SPECULATIVE_HEADER) == ("X-EchoTree-Episode", "X-EchoTree-Speculative")


def test_tags_travel_with_the_trial():
    model, rows = Model(), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    early.candidate(body("A"), "sha-A", tag=dict(call=2, capture=7))
    model.let_finish("A")
    _, _, info = early.reply(body("A"))
    assert info["tag"] == dict(call=2, capture=7) and rows[0]["tag"] == dict(call=2, capture=7)


def test_prefill_runs_in_the_background():
    model, rows = Model(), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    assert early.prefill(None) is False
    assert early.prefill(dict(model="m", frame="prefix", messages=[], max_tokens=1)) is True
    early.close()
    assert model.log == [("start", "prefix", False), ("done", "prefix")]
    assert rows == [dict(kind="prefill", seconds=rows[0]["seconds"], status=200, usage=dict(prompt_tokens=10))]
    assert early.counts["prefills"] == 1


def test_a_failed_prefill_is_recorded_not_raised():
    model, rows = Model(broken=["prefix"]), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    assert early.prefill(body("prefix")) is True
    early.close()
    assert rows == [dict(kind="prefill", seconds=rows[0]["seconds"], status=None, usage=None)]


def test_a_failed_trial_is_handed_to_the_caller():
    model, rows = Model(broken=["A"]), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    early.candidate(body("A"), "sha-A")
    status, reply, info = early.reply(body("A"))                           # the trial's request raised
    assert status is None and "ConnectionError" in reply["error"] and info["source"] == "trial_failed"
    assert rows == [] and early.counts["kept"] == 0 and early.trial is None

    class Cancelling(Model):                                               # the server cancelled the trial by itself
        def chat(self, body, headers):
            return 200, dict(cancelled=True, speculative=headers[SPECULATIVE_HEADER], kept_tokens=0)
    early = EarlyInference(Cancelling(), EPISODE)
    early.candidate(body("A"), "sha-A")
    status, reply, info = early.reply(body("A"))
    assert status == 200 and reply["cancelled"] is True and info["source"] == "trial_failed"


def test_a_failed_direct_request_raises():
    early = EarlyInference(Model(broken=["A"]), EPISODE)
    try:
        early.reply(body("A"))
    except ConnectionError:
        pass
    else:
        raise AssertionError("the failure of a direct request was swallowed")
    assert early.counts["direct"] == 1


def test_close_cancels_the_open_trial_once():
    model, rows = Model(), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    early.candidate(body("A"), "sha-A")
    early.close()
    early.close()
    assert len(model.cancelled) == 1 and [r["outcome"] for r in rows] == ["episode_end"]
    assert early.counts == dict(prefills=0, trials=1, kept=0, replaced=0, other_body=0, episode_end=1, direct=0)


def test_close_tells_the_server_that_the_episode_is_over():
    model, rows = Model(), []
    early = EarlyInference(model, EPISODE, record=rows.append)
    early.reply(body("A"))
    early.close()
    early.close()
    assert model.forgotten == [EPISODE] and rows == []                      # once, and nothing to record
    model, rows = Model(), []
    model.forget_fails = True
    EarlyInference(model, EPISODE, record=rows.append).close()              # a failure is recorded, not raised
    assert [row["kind"] for row in rows] == ["forget"] and "connection refused" in rows[0]["error"]


def test_episode_ids():
    first, second = new_episode_id(), new_episode_id()
    assert re.fullmatch(r"[0-9a-f]{32}", first) and first != second
    for good in (first, "run-1/03:a@b+c=d.e_f", "x" * 128):
        assert EarlyInference(Model(), good).episode_id == good
    for bad in ("", "has space", "x" * 129, "line\nbreak", None, 5):
        try:
            EarlyInference(Model(), bad)
        except ValueError:
            continue
        raise AssertionError(f"episode id {bad!r} was accepted")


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
