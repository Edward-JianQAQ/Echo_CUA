"""EchoWait around an OpenCUA agent (``echowait.osworld.opencua``): fake server, fake desktop, no VM.

Run: ``python tests/test_osworld_opencua.py`` or ``pytest tests/test_osworld_opencua.py``.

The tests run on an agent with the official agent's structure (``echowait_fakes.OpenCUAStyleAgent``). With
``OSWORLD_ROOT`` set to an OSWorld checkout, the last three also run OSWorld's own ``OpenCUAAgent`` and
its run loop ``lib_run_single.run_single_example_opencua``.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS)]      # the package, and the helper modules next to this file

import osworld_official as official  # noqa: E402
from echowait import Frame, PolicyClient, prefill_body  # noqa: E402
from echowait.osworld import EchoWaitEnv  # noqa: E402
from echowait.osworld.opencua import PLACEHOLDER, OpenCUASession, attach, next_request  # noqa: E402
from echowait_fakes import (Clock, Desktop, OpenCUAStyleAgent, Server, completion, png, raises,  # noqa: E402
                            run_loop, screenshot_of, wait_for)

EPISODE = "run-1/task-03"
LOADS = [(0.0, b"loading"), (0.8, b"half"), (1.4, b"done")]


def on_screenshot(**special):
    """A model that answers "reply on <screenshot>", or what ``special`` says for a screenshot."""
    return lambda body: special.get(screenshot_of(body), "reply on " + screenshot_of(body))


def frame(index, image):
    return Frame(index, image, 0.0, 0.0)


def attached(server, agent=None, reaction=None, **options):
    clock = Clock()
    env = Desktop(clock, b"start", reaction)
    hook = EchoWaitEnv(env, clock=clock, sleep=clock.sleep, changed=lambda a, b: a != b).install()
    client = PolicyClient("http://server", api_key="k", transport=server.transport())
    rows = []
    agent = agent or OpenCUAStyleAgent()
    session = attach(agent, hook, client, EPISODE, record=rows.append, **options)
    return SimpleNamespace(clock=clock, env=env, hook=hook, client=client, rows=rows, agent=agent, session=session)


# ---------------------------------------------------------------- the request the agent would send

def test_next_request_leaves_the_agent_alone():
    agent = OpenCUAStyleAgent()
    agent.predict("task", {"screenshot": b"shot1"})
    wrapped, plain = [], agent.predict
    agent.predict = lambda instruction, obs: wrapped.append(obs) or plain(instruction, obs)    # an instance wrapper
    before = (list(agent.observations), list(agent.actions), list(agent.cots), agent.sent)
    payload = next_request(agent, "task", b"shot2")
    assert (agent.observations, agent.actions, agent.cots, agent.sent) == before and wrapped == []
    assert [m["role"] for m in payload["messages"]] == ["system", "user", "assistant", "user"]
    assert screenshot_of(payload) == "shot2" and payload["temperature"] == 0
    seen = []
    agent.call_llm = lambda sent, model: seen.append(sent) or "reply 2"
    agent.predict("task", {"screenshot": b"shot2"})                 # the real call sends exactly that request
    assert seen == [payload] and wrapped == [{"screenshot": b"shot2"}] and len(agent.actions) == 2


def test_the_prefill_is_the_next_request_without_its_final_message():
    agent = OpenCUAStyleAgent()
    assert prefill_body(next_request(agent, "task", b"shot1")) is None      # a first call: nothing to prefill
    agent.predict("task", {"screenshot": b"shot1"})
    payload = next_request(agent, "task", b"shot2")
    assert prefill_body(next_request(agent, "task", PLACEHOLDER)) == dict(
        model="m", messages=payload["messages"][:-1], max_tokens=1, temperature=0, top_p=0.9)
    assert payload["messages"][-2]["role"] == "assistant"


# ---------------------------------------------------------------- the session

def test_the_agents_call_is_answered_by_the_kept_trial():
    server = Server(on_screenshot(), hold=True)
    s = attached(server)
    assert isinstance(s.session, OpenCUASession)
    response, _, _ = s.agent.predict("task", {"screenshot": b"shot1"})          # call 1: no trial, sent directly
    assert response == "reply on shot1" and s.rows[0] == dict(kind="reply", call=1, source="direct", head_start_s=0.0,
                                                               waited_s=s.rows[0]["waited_s"])
    wait_for(lambda: len(server.chats("prefill")) == 1)                         # the prefill after the reply
    history = (list(s.agent.observations), list(s.agent.actions))
    assert s.hook.on_capture(frame(7, b"f1"), "observation") is True
    assert s.hook.on_capture(frame(8, b"f1"), "recheck") is False               # the same bytes: the trial runs on
    assert s.hook.on_capture(frame(9, b"f2"), "recheck") is True                # other bytes: replaced
    assert (s.agent.observations, s.agent.actions) == history and s.session.calls == 1
    server.finish.set()
    response, _, _ = s.agent.predict("task", {"screenshot": b"f2"})             # the released screenshot
    assert response == "reply on f2" and s.session.calls == 2 and len(s.agent.actions) == 2
    counts = s.session.close()
    assert counts == dict(prefills=2, trials=2, kept=1, replaced=1, other_body=0, episode_end=0, direct=1)
    replies = [r for r in s.rows if r["kind"] == "reply"]
    assert [(r["call"], r["source"]) for r in replies] == [(1, "direct"), (2, "trial")]
    assert replies[1]["tag"] == dict(call=2, capture=9, purpose="recheck")
    trials = [r for r in s.rows if r["kind"] == "trial"]
    assert [(r["outcome"], r["tag"]["capture"]) for r in trials] == [("replaced", 7), ("kept", 9)]
    assert trials[0]["kept_tokens"] == 7 and len(trials[0]["key"]) == 64
    # what the server saw: one direct request, two trials (one cancelled), two prefills
    assert [(c["kind"], screenshot_of(c["body"]), c["outcome"]) for c in server.chats() if c["kind"] != "prefill"] == [
        ("direct", "shot1", "done"), ("trial", "f1", "cancelled"), ("trial", "f2", "done")]
    assert server.kinds().count("cancel") == 1 and len(server.chats("prefill")) == 2
    assert all(c["episode"] == EPISODE for c in server.chats() if c["kind"] != "prefill")
    assert all(c["episode"] is None and c["token"] is None and c["body"]["max_tokens"] == 1
               for c in server.chats("prefill"))
    assert all(c["authorization"] == "Bearer k" for c in server.chats())
    s.client.close()


def test_with_both_switches_off_every_call_is_one_direct_request():
    server = Server(on_screenshot())
    s = attached(server, prefill=False, speculative=False)
    s.agent.predict("task", {"screenshot": b"shot1"})
    assert s.hook.on_capture(frame(1, b"f1"), "observation") is False
    s.agent.predict("task", {"screenshot": b"f1"})
    counts = s.session.close()
    assert server.kinds() == ["direct", "direct"]
    assert counts["direct"] == 2 and counts["trials"] == counts["prefills"] == 0
    for options, kinds in ((dict(speculative=False), ["direct", "prefill"]),
                           (dict(prefill=False), ["direct", "trial"])):
        server = Server(on_screenshot())
        s = attached(server, **options)
        s.agent.predict("task", {"screenshot": b"shot1"})
        s.hook.on_capture(frame(1, b"f1"), "observation")
        s.session.close()
        assert server.kinds()[:2] == kinds, options


def test_no_prefill_after_a_reply_that_ends_the_task():
    for final in ("DONE", "FAIL"):
        server = Server(on_screenshot(last=final))
        s = attached(server)
        assert s.agent.predict("task", {"screenshot": b"last"})[1] == [final]
        assert s.session.close()["prefills"] == 0 and server.kinds() == ["direct"]
    server = Server(on_screenshot(still="WAIT"))
    s = attached(server)
    assert s.agent.predict("task", {"screenshot": b"still"})[1] == ["WAIT"]
    assert s.session.close()["prefills"] == 1


def test_a_failed_or_unfinished_reply_goes_to_the_agents_own_retry_loop():
    server = Server(on_screenshot(), fail={1: 500})
    s = attached(server, prefill=False)
    assert s.agent.predict("task", {"screenshot": b"shot1"})[0] == "reply on shot1"
    assert [c["body"]["temperature"] for c in server.chats("direct")] == [0, 0.2]      # the agent asked again
    assert [(r["call"], r["source"]) for r in s.rows] == [(1, "direct"), (2, "direct")]

    def cut_off(body):
        answer = completion("cut off")
        answer["choices"][0]["finish_reason"] = "length" if body["temperature"] == 0 else "stop"
        return answer
    server = Server(cut_off)
    s = attached(server, prefill=False)
    assert s.agent.predict("task", {"screenshot": b"shot1"})[0] == "cut off" and len(server.chats("direct")) == 2
    s.session.early.reply = lambda body: (200, {"cancelled": True}, dict(source="trial_failed", head_start_s=0.1,
                                                                         waited_s=0.0, tag=None))
    raises(RuntimeError, s.session._call_llm, {"model": "m"}, "m", match="the model request failed")


def test_close_gives_agent_and_environment_their_attributes_back():
    server = Server(on_screenshot())
    s = attached(server)
    assert {"predict", "call_llm"} <= set(vars(s.agent)) and s.hook.on_capture is not None
    s.agent.predict("task", {"screenshot": b"shot1"})
    counts = s.session.close()
    assert counts == dict(prefills=1, trials=0, kept=0, replaced=0, other_body=0, episode_end=0, direct=1)
    assert not {"predict", "call_llm"} & set(vars(s.agent)) and s.hook.on_capture is None
    assert s.env.evaluate.__func__ is Desktop.evaluate
    assert s.session.close() == counts                                          # closing twice is fine
    assert s.agent.predict("task", {"screenshot": b"shot2"})[0] == "reply 1"    # the agent's own call_llm again


def test_one_task_through_the_run_loop():
    server = Server(on_screenshot(done="DONE"))
    s = attached(server, reaction=LOADS)
    assert run_loop(s.agent, s.env, {"instruction": "Open the menu"}) == 1.0
    assert s.env.actions == ["pyautogui.click(1, 1)", "DONE"] and s.env.evaluations == 1
    assert [o["screenshot"] for o in s.agent.observations] == [b"start", b"done"]
    # grading stopped the session and closed the hook
    assert s.session.early.trial is None and s.env.step.__func__ is Desktop.step
    counts = s.session.close()
    assert counts == dict(prefills=1, trials=3, kept=1, replaced=2, other_body=0, episode_end=0, direct=1)
    trials = [(c["kind"], screenshot_of(c["body"])) for c in server.chats() if c["kind"] in ("direct", "trial")]
    assert trials == [("direct", "start"), ("trial", "loading"), ("trial", "half"), ("trial", "done")]
    assert [r["source"] for r in s.rows if r["kind"] == "reply"] == ["direct", "trial"]
    kept = [r for r in s.rows if r["kind"] == "trial" and r["outcome"] == "kept"]
    assert [r["tag"] for r in kept] == [dict(call=2, capture=3, purpose="recheck")]


# ---------------------------------------------------------------- with OSWORLD_ROOT: the official agent and loop

OFFICIAL_CLICK = ("## Thought:\nThe menu button is in the middle of the screen.\n\n"
                  "## Action:\nClick the menu button.\n\n## Code:\n```python\npyautogui.click(x=960, y=540)\n```")
OFFICIAL_DONE = ("## Thought:\nThe menu is open.\n\n## Action:\nThe task is complete.\n\n"
                 "## Code:\n```code\ncomputer.terminate(status=\"success\")\n```")


def by_step(*replies):
    """A model that answers by the number of earlier steps in the request."""
    return lambda body: replies[min(sum(m["role"] == "assistant" for m in body["messages"]), len(replies) - 1)]


def test_official_agent_the_shadow_request_is_the_real_request():
    if not official.available("test_official_agent_the_shadow_request_is_the_real_request"):
        return
    server = Server(by_step(OFFICIAL_CLICK))
    s = attached(server, agent=official.opencua_agent(), prefill=False)
    for step, shot in enumerate((png((10, 70, 130), (64, 48)), png((130, 70, 10), (64, 48)), b"any bytes")):
        before = (list(s.agent.observations), list(s.agent.actions), list(s.agent.cots))
        expected = next_request(s.agent, "Open the menu", shot)
        assert (s.agent.observations, s.agent.actions, s.agent.cots) == before and len(server.requests) == step
        _, actions, _ = s.agent.predict("Open the menu", {"screenshot": shot})
        assert server.chats("direct")[-1]["body"] == expected and actions[0].startswith("pyautogui.click(")
        assert [m["role"] for m in expected["messages"]] == ["system"] + ["user", "assistant"] * step + ["user"]
    assert set(expected) == {"model", "messages", "max_tokens", "top_p", "temperature"} and expected["temperature"] == 0
    assert type(s.agent).predict is sys.modules["mm_agents.opencua.opencua_agent"].OpenCUAAgent.predict
    s.session.close()


def test_official_agent_prefill_and_kept_trial():
    if not official.available("test_official_agent_prefill_and_kept_trial"):
        return
    server = Server(by_step(OFFICIAL_CLICK, OFFICIAL_DONE), hold=True)
    s = attached(server, agent=official.opencua_agent())
    first, early, final = (png(colour, (64, 48)) for colour in ((9, 9, 9), (50, 0, 0), (0, 50, 0)))
    s.agent.predict("Open the menu", {"screenshot": first})
    wait_for(lambda: len(server.chats("prefill")) == 1)
    s.hook.on_capture(frame(1, early), "observation")
    s.hook.on_capture(frame(2, final), "recheck")                               # other bytes: cancel, start again
    server.finish.set()
    _, actions, _ = s.agent.predict("Open the menu", {"screenshot": final})     # answered by the running trial
    assert actions == ["DONE"]
    counts = s.session.close()
    assert counts == dict(prefills=1, trials=2, kept=1, replaced=1, other_body=0, episode_end=0, direct=1)
    direct, cancelled, kept = server.chats("direct")[0], *server.chats("trial")
    (prefill,) = server.chats("prefill")
    assert (cancelled["outcome"], kept["outcome"]) == ("cancelled", "done")
    assert prefill["body"] == dict(model="opencua-7b", messages=kept["body"]["messages"][:-1], max_tokens=1,
                                   temperature=0, top_p=0.9)
    before, after = direct["body"]["messages"], kept["body"]["messages"]
    assert len(after) == 4 and after[0] == before[0] and after[1]["content"] == before[1]["content"][:1]


def test_official_run_loop_with_early_inference():
    if not official.available("test_official_run_loop_with_early_inference"):
        return
    server = Server(by_step(OFFICIAL_CLICK, OFFICIAL_DONE))
    s = attached(server, agent=official.opencua_agent(), reaction=LOADS)
    example, scores, slept = {"id": "example-opencua", "instruction": "Open the menu"}, [], []
    with tempfile.TemporaryDirectory() as folder, official.run_loop(example, slept) as loop:
        loop.run_single_example_opencua(s.agent, s.env, example, 15, example["instruction"],
                                        SimpleNamespace(sleep_after_execution=0), folder, scores)
        steps = [json.loads(line) for line in (Path(folder) / "traj.jsonl").read_text().splitlines()]
        assert (Path(folder) / "result.txt").read_text() == "1.0\n" and len(list(Path(folder).glob("step_*.png"))) == 2
    assert scores == [1.0] and slept == [60, 20] and s.env.controller.recording == ["start", "recording.mp4"]
    assert len(s.env.actions) == 2 and s.env.actions[0].startswith("pyautogui.click(") and s.env.actions[1] == "DONE"
    assert [step["info"] for step in steps] == [{"echowait": "static"}, {"echowait": "terminal"}]
    assert [o["screenshot"] for o in s.agent.observations] == [b"start", b"done"]
    counts = s.session.close()
    assert counts == dict(prefills=1, trials=3, kept=1, replaced=2, other_body=0, episode_end=0, direct=1)
    assert s.env.step.__func__ is Desktop.step and s.env.evaluations == 1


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
