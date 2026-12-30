"""EchoWait around a GUI-Owl agent (``echowait.osworld.guiowl``): fake server, fake desktop, no VM.

Run: ``python tests/test_osworld_guiowl.py`` or ``pytest tests/test_osworld_guiowl.py``.

The agent tests run on a stand-in with the official agent module's interface (``owl_double``). With
``OSWORLD_ROOT`` set to an OSWorld checkout they run a second time on OSWorld's own
``mm_agents.owl_agent`` and, for the run loop, on ``lib_run_single.run_single_example``.
"""
import base64
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import random
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from PIL import Image

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS)]      # the package, and the helper modules next to this file

import osworld_official as official  # noqa: E402
import owl_double  # noqa: E402
from echowait import ChatReply, Frame, PolicyClient  # noqa: E402
from echowait.osworld import AdapterAbort, EchoWaitEnv, guiowl  # noqa: E402
from echowait_fakes import Clock, Desktop, Server, png, raises, run_loop, wait_for  # noqa: E402

EPISODE = "run-1/task-03"
MODEL = "gui-owl-7b"
SIZE = (448, 280)           # between the agent's pixel bounds: such a screenshot is sent at its own size


def reply_text(action, conclusion):
    call = json.dumps({"name": "computer_use", "arguments": action})
    return (f"<thinking>{conclusion}</thinking>\n<tool_call>\n{call}\n</tool_call>\n"
            f"<conclusion>{conclusion}</conclusion>")


class Double:
    """The stand-in agent: it answers a reply with a click, and DONE with DONE."""
    module = owl_double
    click, done = "Open the menu.", "DONE"

    @staticmethod
    def agent():
        return owl_double.OwlAgent(model=MODEL, api_url="http://server/v1", api_key="k", **guiowl.OFFICIAL_SETTINGS)

    @staticmethod
    def action(step):
        return f"pyautogui.click({step}, 1)"


class Official:
    """OSWorld's agent, built by the adapter."""
    click = reply_text({"action": "click", "coordinate": [966, 546]}, "Clicked the button.")
    done = reply_text({"action": "terminate", "status": "success"}, "The task is done.")

    @staticmethod
    def agent():
        Official.module = official.owl_module()
        return guiowl.build_agent(MODEL, "http://server/v1", "k")

    @staticmethod
    def action(step):
        return "import pyautogui\nimport time\n\npyautogui.click(960.0, 540.0, button='left')"


def flavours():
    return [Double, Official] if official.OSWORLD_ROOT else [Double]


@contextlib.contextmanager
def quiet():
    """The official ``predict`` prints a line per call; keep the test output readable."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def by_step(*replies):
    """A model that answers by the number of earlier steps the prompt lists."""
    def answer(body):
        text = body["messages"][-1]["content"][0]["text"]
        return replies[min(len(re.findall(r"Step \d+: ", text)), len(replies) - 1)]
    return answer


def frame(index, image):
    return Frame(index, image, 0.0, 0.0)


def jpeg_url(png_bytes):
    return guiowl.jpeg_data_url(base64.b64encode(png_bytes).decode("ascii"))


def attached(server, flavour=Double, reaction=None, first=None, **options):
    clock = Clock()
    env = Desktop(clock, first or png((120, 120, 120), SIZE), reaction)
    hook = EchoWaitEnv(env, clock=clock, sleep=clock.sleep, changed=lambda a, b: a != b).install()
    client = PolicyClient("http://server", api_key="k", transport=server.transport())
    rows, agent = [], flavour.agent()
    session = guiowl.attach(agent, hook, client, EPISODE, record=rows.append, **options)
    return SimpleNamespace(clock=clock, env=env, hook=hook, client=client, rows=rows, agent=agent, session=session,
                           module=flavour.module)


def text_and_images(body):
    system, user = body["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    return [part["text"] if part["type"] == "text" else ("IMAGE", part["image_url"]["url"]) for part in user["content"]]


STEP_1 = {"type": "text", "text": "Screenshot of step 1:\n"}


def image_part(name):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + name}}


def owl_body(parts):
    content = [{"type": "text", "text": "Please generate the next move ..."}] + parts
    return dict(model=MODEL, messages=[{"role": "system", "content": [{"type": "text", "text": "sys"}]},
                                       {"role": "user", "content": content}],
                max_tokens=2048, temperature=0.0, top_p=0.9, repetition_penalty=1.0, top_k=-1)


# ---------------------------------------------------------------- the pieces

def test_prefill_body():
    first = owl_body([guiowl.CURRENT_SCREENSHOT, image_part("a")])
    assert guiowl.prefill_body(first) is None                       # a first call has nothing to prefill
    later = owl_body([STEP_1, image_part("a"), guiowl.CURRENT_SCREENSHOT, image_part("b")])
    assert guiowl.prefill_body(later) == dict(
        model=MODEL, max_tokens=1, temperature=0, top_p=0.9,
        messages=[later["messages"][0], dict(later["messages"][1], content=later["messages"][1]["content"][:-2])])
    assert later["messages"][1]["content"][-2:] == [guiowl.CURRENT_SCREENSHOT, image_part("b")]     # left as it was
    other = owl_body([STEP_1, image_part("a"), {"type": "text", "text": "x"}, image_part("b")])
    assert guiowl.prefill_body(other) is None                       # not the agent's shape


def test_shape_sets_repetition_penalty_one_and_leaves_the_rest():
    arguments = dict(model=MODEL, messages=[{"role": "user", "content": []}], max_tokens=2048, temperature=0.0,
                     top_p=0.9, extra_body={"repetition_penalty": 1.05, "top_k": -1})
    before = json.dumps(arguments, sort_keys=True)
    sent = guiowl.shape(arguments)
    assert json.dumps(arguments, sort_keys=True) == before          # the agent's dicts are not changed
    assert sent["extra_body"] == {"repetition_penalty": 1.0, "top_k": -1} and guiowl.REPETITION_PENALTY == 1.0
    assert sent == dict(arguments, extra_body=sent["extra_body"])   # everything else is the agent's
    assert guiowl.shape(dict(model=MODEL))["extra_body"] == {"repetition_penalty": 1.0}


def test_agent_settings():
    assert guiowl.OFFICIAL_SETTINGS == dict(history_n=2, action_space="pyautogui", observation_type="screenshot",
                                            top_p=0.9, temperature=0.0, engine="openai", max_trajectory_length=15)


def test_the_inline_jpeg_is_the_jpeg_of_the_decoded_png():
    out = io.BytesIO()
    Image.new("RGBA", (40, 30), (10, 200, 30, 128)).save(out, format="PNG")
    url = jpeg_url(out.getvalue())
    assert url.startswith("data:image/jpeg;base64,")
    data = base64.b64decode(url.split(",", 1)[1])
    expected = io.BytesIO()
    Image.open(io.BytesIO(out.getvalue())).convert("RGB").save(expected, format="JPEG")
    assert data == expected.getvalue()
    with Image.open(io.BytesIO(data)) as image:
        assert (image.format, image.mode, image.size) == ("JPEG", "RGB", (40, 30))


def test_the_oss2_stand_in_refuses_every_use():
    real = sys.modules.pop("oss2", None)
    try:
        if importlib.util.find_spec("oss2") is not None:
            return                                                  # the real SDK is installed: no stand-in here
        assert guiowl.oss2_stand_in() is True
        import oss2
        raises(RuntimeError, oss2.Auth, "a", "b")
        raises(RuntimeError, oss2.Bucket, None, "endpoint", "bucket")
        assert guiowl.oss2_stand_in() is True                       # asking again changes nothing
    finally:
        sys.modules.pop("oss2", None)
        if real is not None:
            sys.modules["oss2"] = real


def test_the_direct_jpeg_path_refuses_a_png_string():
    raises(RuntimeError, guiowl._jpeg_url, "iVBORw0KGgo=", match="PNG string")


class FixedSession:
    def __init__(self, result):
        self.result, self.bodies = result, []

    def answer(self, body):
        self.bodies.append(body)
        return self.result


def chat_request(path="/v1/chat/completions", method="POST", body=b'{"m": 1}'):
    return httpx.Request(method, "http://localhost" + path, content=body)


def test_the_transport_passes_the_servers_reply_through():
    passed = []

    class Inner(httpx.BaseTransport):
        def handle_request(self, request):
            passed.append(request.url.path)
            return httpx.Response(204)
    busy = httpx.Response(503, headers={"x-request-id": "r9", "retry-after": "2", "content-type": "application/json"},
                          content=b'{"error": {"message": "busy"}}')
    session = FixedSession((503, ChatReply.of(busy), dict(source="direct")))
    response = guiowl.EarlyTransport(Inner(), session).handle_request(chat_request())
    assert (response.status_code, response.headers.get("x-request-id"), response.headers.get("retry-after"),
            response.content) == (503, "r9", "2", b'{"error": {"message": "busy"}}')
    assert session.bodies == [{"m": 1}] and passed == []
    other = guiowl.EarlyTransport(Inner(), session).handle_request(chat_request("/v1/models", "GET", b""))
    assert other.status_code == 204 and passed == ["/v1/models"]    # every other request: as it is
    unsent = FixedSession((None, {"error": "refused"}, dict(source="trial_failed")))
    raises(httpx.ConnectError, guiowl.EarlyTransport(Inner(), unsent).handle_request, chat_request(), match="refused")
    cancelled = ChatReply.of(httpx.Response(200, json={"cancelled": True, "speculative": "t"}))
    aborted = FixedSession((200, cancelled, dict(source="trial_failed")))
    raises(AdapterAbort, guiowl.EarlyTransport(Inner(), aborted).handle_request, chat_request(), match="cancelled")
    assert not issubclass(AdapterAbort, Exception)                  # no retry loop swallows it


def test_the_builder_runs_in_order_and_reports_failures():
    builder, order = guiowl.Builder(), []
    for i in range(5):
        builder.submit(lambda i=i: (time.sleep(0.01), order.append(i)))
    builder.drain()
    assert order == [0, 1, 2, 3, 4]

    def broken():
        raise ValueError("bad build")
    builder.submit(broken)
    builder.submit(lambda: order.append("after the failure"))
    raises(AdapterAbort, builder.drain, match="bad build")
    assert order[-1] == 4
    builder.close()
    builder.close()                                                 # closing twice is fine
    builder.submit(lambda: order.append("after close"))            # nothing runs any more
    assert order[-1] == 4


def test_a_newer_capture_drops_the_capture_builds_not_yet_started():
    skipped, ran, started = [], [], threading.Event()
    builder = guiowl.Builder(on_skip=skipped.append)

    def slow():
        started.set()
        time.sleep(0.2)
        ran.append("A")
    builder.submit(slow, capture_tag=dict(capture=1))
    assert started.wait(5)                                          # A is running: it is never dropped
    builder.submit(lambda: ran.append("B"), capture_tag=dict(capture=2))
    builder.submit(lambda: ran.append("P"))                         # a prefill: never dropped
    builder.submit(lambda: ran.append("C"), capture_tag=dict(capture=3))    # drops B
    builder.drain()
    assert ran == ["A", "P", "C"] and skipped == [dict(capture=2)]
    builder.close()


class SlowShadows:
    """The shadow builder's surface, with a build that takes ``build_s``."""

    def __init__(self, build_s):
        self.build_s, self.closed, self.started = build_s, False, threading.Event()

    def snapshot(self, agent):
        return list(agent.history_images)

    def body(self, shadow, instruction, screenshot):
        self.started.set()
        time.sleep(self.build_s)
        return {"history": shadow, "shot": screenshot.decode()}

    def close(self):
        self.closed = True


class RecordingEarly:
    def __init__(self):
        self.calls, self.counts = [], {}

    def candidate(self, body, key, tag=None):
        self.calls.append(("candidate", body["shot"], tag, time.monotonic()))

    def reply(self, body):
        self.calls.append(("reply", body, None, time.monotonic()))
        return 200, {}, {}

    def close(self):
        self.calls.append(("close", None, None, time.monotonic()))


def test_on_capture_only_queues_and_the_reply_waits_for_the_builds():
    s = attached(Server(by_step("unused")))
    s.session.shadows.close()
    early, shadows = RecordingEarly(), SlowShadows(0.2)
    s.session.early, s.session.shadows, s.session.instruction = early, shadows, "Open the menu"
    s.agent.history_images = [b"previous"]
    started, spent = time.monotonic(), []
    for capture in (frame(1, b"capture-1"), frame(2, b"capture-2")):
        before = time.monotonic()
        assert s.hook.on_capture(capture, "recheck") is True
        spent.append(time.monotonic() - before)
        assert shadows.started.wait(5)                              # the first build runs; the second one waits
    assert max(spent) < 0.1, spent                                  # the stabilizer is not held up by a build
    status, _, info = s.session.answer({"real": True})
    assert status == 200 and info["drain_s"] >= 0.15                # the reply waited for the second build
    assert [call[0] for call in early.calls] == ["candidate", "candidate", "reply"]
    assert [call[1] for call in early.calls[:2]] == ["capture-1", "capture-2"]
    assert early.calls[0][2] == dict(call=1, capture=1, purpose="recheck")
    assert early.calls[2][3] - started >= 0.4                       # the reply came after both builds
    s.session.close()
    s.session.close()
    assert [call[0] for call in early.calls][-1] == "close" and shadows.closed


# ---------------------------------------------------------------- the agent: stand-in, and official with OSWORLD_ROOT

def history(agent):
    return copy.deepcopy({name: getattr(agent, name) for name in guiowl.HISTORY})


def test_the_request_is_the_agents_with_inline_images_and_repetition_penalty_one():
    for flavour in flavours():
        with quiet():
            server = Server(by_step(flavour.click, flavour.done))
            s = attached(server, flavour, prefill=False, speculative=False)
            first, second = png((30, 60, 90), SIZE), png((90, 60, 30), SIZE)
            assert s.agent.predict("Open the menu", {"screenshot": first}) == (flavour.click, [flavour.action(1)])
            assert s.agent.predict("Open the menu", {"screenshot": second}) == (flavour.done, ["DONE"])
            counts = s.session.close()
        assert counts["direct"] == 2 and server.kinds() == ["direct", "direct"]
        for chat in server.chats():
            settings = {key: value for key, value in chat["body"].items() if key != "messages"}
            assert settings == dict(model=MODEL, max_tokens=2048, temperature=0.0, top_p=0.9, repetition_penalty=1.0,
                                    top_k=-1)
            assert (chat["episode"], chat["token"], chat["authorization"]) == (EPISODE, None, "Bearer k")
        one, two = (text_and_images(chat["body"]) for chat in server.chats())
        assert "Instruction: Open the menu" in one[0]
        assert one[1:] == ["Current screenshot:\n", ("IMAGE", jpeg_url(first))]
        assert "Step 1: " in two[0] and two[1:] == ["Screenshot of step 1:\n", ("IMAGE", jpeg_url(first)),
                                                    "Current screenshot:\n", ("IMAGE", jpeg_url(second))]
        assert s.module.get_image_url is guiowl.jpeg_data_url and type(s.agent).predict is s.module.OwlAgent.predict


def test_the_shadow_leaves_the_agent_untouched_and_builds_the_real_body():
    for flavour in flavours():
        with quiet():
            server = Server(by_step(flavour.click))
            s = attached(server, flavour, prefill=False, speculative=False)
            shadows = s.session.shadows
            for step, shot in enumerate((png((10, 70, 130), SIZE), png((130, 70, 10), SIZE))):
                before, model = history(s.agent), s.agent.llm_client
                candidate = shadows.body(shadows.snapshot(s.agent), "Open the menu", shot)
                assert history(s.agent) == before and s.agent.llm_client is model and len(server.requests) == step
                s.agent.predict("Open the menu", {"screenshot": shot})
                assert server.chats("direct")[-1]["body"] == candidate      # the body the real call sent
            assert len(candidate["messages"][1]["content"]) == 5            # the second call carries the history
            s.session.close()


def test_the_prefill_is_the_next_body_without_the_current_screenshot():
    for flavour in flavours():
        with quiet():
            server = Server(by_step(flavour.click))
            s = attached(server, flavour, speculative=False)
            s.agent.predict("Open the menu", {"screenshot": png((1, 2, 3), SIZE)})
            wait_for(lambda: len(server.chats("prefill")) == 1)
            s.agent.predict("Open the menu", {"screenshot": png((3, 2, 1), SIZE)})
            s.session.close()
        first, real = (chat["body"] for chat in server.chats("direct"))
        prefill = server.chats("prefill")[0]
        assert guiowl.prefill_body(first) is None and guiowl.prefill_body(real) == prefill["body"]
        assert prefill["body"]["messages"][0] == real["messages"][0]
        assert prefill["body"]["messages"][1]["content"] == real["messages"][1]["content"][:-2]
        assert real["messages"][1]["content"][-2] == guiowl.CURRENT_SCREENSHOT
        assert {k: v for k, v in prefill["body"].items() if k != "messages"} == dict(model=MODEL, max_tokens=1,
                                                                                    temperature=0, top_p=0.9)
        assert (prefill["episode"], prefill["token"]) == (None, None)   # it stays out of the episode's history


def busy_png(mode, size, seed):
    """A screenshot of random pixels (a busy screen) in Pillow mode ``mode``."""
    rng = random.Random(seed)
    bands = {"RGB": 3, "RGBA": 4, "L": 1, "P": 1}[mode]
    image = Image.frombytes(mode, size, rng.randbytes(size[0] * size[1] * bands))
    if mode == "P":
        image.putpalette(rng.randbytes(768))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def test_the_direct_jpeg_shadow_body_equals_the_real_body():
    """Busy screens, the modes ``predict`` converts, and sizes it rescales: the shadow's body, its images
    encoded to JPEG directly, equals the body the agent's own PNG-then-JPEG path sends."""
    for flavour in flavours():
        for mode, size in (("RGB", (1920, 1080)), ("RGBA", (640, 360)), ("P", (640, 360)), ("L", (320, 200)),
                           ("RGB", (2560, 1440))):
            with quiet():
                server = Server(by_step(flavour.click))
                s = attached(server, flavour, prefill=False, speculative=False)
                for seed in (1, 2):
                    shot = busy_png(mode, size, seed)
                    candidate = s.session.shadows.body(s.session.shadows.snapshot(s.agent), "Open the menu", shot)
                    s.agent.predict("Open the menu", {"screenshot": shot})
                    assert server.chats("direct")[-1]["body"] == candidate, (flavour.__name__, mode, size, seed)
                assert len(candidate["messages"][1]["content"]) == 5
                s.session.close()


def test_the_shadow_predict_is_the_class_code_and_leaves_the_module_alone():
    for flavour in flavours():
        counted, originals = [], (guiowl._prepared, guiowl._jpeg_url)

        def counting(function):
            def wrapper(*args):
                counted.append(function.__name__)
                return function(*args)
            return wrapper
        guiowl._prepared, guiowl._jpeg_url = counting(guiowl._prepared), counting(guiowl._jpeg_url)
        try:
            with quiet():
                server = Server(by_step(flavour.click))
                s = attached(server, flavour, prefill=False, speculative=False)
                module, shadows = s.module, s.session.shadows
                before = (module.pil_to_base64, module.get_image_url)      # as attach left the module
                assert shadows.predict is None                              # made at the first build
                shot = png((5, 6, 7), SIZE)
                shadows.body(shadows.snapshot(s.agent), "Open the menu", shot)
                assert counted == ["_prepared", "_jpeg_url"]                # a first call: one image, the direct path
                assert shadows.predict.__code__ is type(s.agent).predict.__code__
                assert shadows.predict.__globals__ is not vars(module)
                assert shadows.predict.__globals__["pil_to_base64"] is guiowl._prepared
                assert shadows.predict.__globals__["get_image_url"] is guiowl._jpeg_url
                assert (module.pil_to_base64, module.get_image_url) == before and before[1] is guiowl.jpeg_data_url
                s.agent.predict("Open the menu", {"screenshot": shot})      # the agent's own call: its own path
                assert counted == ["_prepared", "_jpeg_url"]
                assert text_and_images(server.chats("direct")[-1]["body"])[-1] == ("IMAGE", jpeg_url(shot))
                s.session.close()
        finally:
            guiowl._prepared, guiowl._jpeg_url = originals


def test_end_to_end_with_the_server():
    for flavour in flavours():
        with quiet():
            server = Server(by_step(flavour.click, flavour.click, flavour.done))
            s = attached(server, flavour)
            first, early, final, last = (png(c, SIZE) for c in ((9, 9, 9), (50, 0, 0), (0, 50, 0), (0, 0, 50)))
            result = s.agent.predict("Open the menu", {"screenshot": first})       # call 1: sent directly
            assert result[1] == [flavour.action(1)] and s.session.replies == 1
            wait_for(lambda: len(server.chats("prefill")) == 1)                    # the prefill of the next prompt
            server.finish.clear()                                                  # trials now run until released
            s.hook.on_capture(frame(1, early), "observation")
            s.session.builder.drain()
            wait_for(lambda: len(server.chats("trial")) == 1)
            s.hook.on_capture(frame(2, final), "recheck")                          # other bytes: cancel, start again
            s.session.builder.drain()
            server.finish.set()
            result = s.agent.predict("Open the menu", {"screenshot": final})       # answered by the running trial
            assert result[1] == [flavour.action(2)] and s.session.replies == 2
            result = s.agent.predict("Open the menu", {"screenshot": last})        # call 3: sent directly
            assert result[1] == ["DONE"] and s.session.replies == 3
            counts = s.session.close()
        assert counts == dict(prefills=2, trials=2, kept=1, replaced=1, other_body=0, episode_end=0, direct=2), counts
        trials = [r for r in s.rows if r["kind"] == "trial"]
        assert [(r["outcome"], r["tag"]) for r in trials] == [
            ("replaced", dict(call=2, capture=1, purpose="observation")),
            ("kept", dict(call=2, capture=2, purpose="recheck"))]
        assert trials[0]["finished_before_cancel"] is False and trials[0]["kept_tokens"] == 7
        assert trials[1]["key"] == hashlib.sha256(final).hexdigest()
        replies = [r for r in s.rows if r["kind"] == "reply"]
        assert [(r["source"], r["call"]) for r in replies] == [("direct", 1), ("trial", 2), ("direct", 3)]
        assert all(r["drain_s"] >= 0 for r in replies)
        assert [r["status"] for r in s.rows if r["kind"] == "prefill"] == [200, 200]
        # the server's side of the same story
        assert [(c["kind"], c["outcome"]) for c in server.chats() if c["kind"] != "prefill"] == [
            ("direct", "done"), ("trial", "cancelled"), ("trial", "done"), ("direct", "done")]
        assert server.kinds().count("cancel") == 1 and len(server.chats("prefill")) == 2
        assert all(c["episode"] == EPISODE for c in server.chats() if c["kind"] != "prefill")
        assert all((c["episode"], c["token"]) == (None, None) for c in server.chats("prefill"))
        cancelled, kept = server.chats("trial")
        assert text_and_images(cancelled["body"])[-1] == ("IMAGE", jpeg_url(early))
        assert text_and_images(kept["body"])[1:] == ["Screenshot of step 1:\n", ("IMAGE", jpeg_url(first)),
                                                     "Current screenshot:\n", ("IMAGE", jpeg_url(final))]
        assert len(s.agent.history_responses) == 3 and s.agent.llm_client is not s.session.model    # given back


def test_one_task_through_the_run_loop():
    """The whole composition: the hook's polling on a fake desktop, a trial per capture, the released
    screenshot's trial kept, and the stabilizer's timing the same as without early inference."""
    for flavour in flavours():
        loading, half, done = png((200, 0, 0), SIZE), png((0, 200, 0), SIZE), png((0, 0, 200), SIZE)
        server = Server(by_step(flavour.click, flavour.done))
        with quiet():
            s = attached(server, flavour, reaction=[(0.0, loading), (0.8, half), (1.4, done)])
            releases = []
            s.hook.stabilizer.record = releases.append
            example = {"id": "example-gui-owl", "instruction": "Open the menu"}
            if flavour is Double:
                assert run_loop(s.agent, s.env, example) == 1.0
            else:
                scores, slept = [], []
                with tempfile.TemporaryDirectory() as folder, official.run_loop(example, slept) as loop:
                    loop_args = SimpleNamespace(sleep_after_execution=0, result_dir=str(Path(folder) / "all"))
                    loop.run_single_example(s.agent, s.env, example, 15, example["instruction"], loop_args, folder,
                                            scores)
                    assert (Path(folder) / "result.txt").read_text() == "1.0\n"
                    assert json.loads((Path(folder) / "all/summary/results.json").read_text())[0]["score"] == 1.0
                assert scores == [1.0] and slept == [60, 20]
                assert s.env.controller.recording == ["start", "recording.mp4"]
            counts = s.session.close()
        assert s.env.actions == [flavour.action(1), "DONE"] and s.env.evaluations == 1
        assert s.env.step.__func__ is Desktop.step                              # grading closed the hook
        waits = [(r["reason"], r["captures"], round(r["wait_s"], 2)) for r in releases if r["kind"] == "release"]
        assert waits == [("static", [1, 2, 3, 4], 2.72)]
        # The fake clock makes captures arrive faster than builds run, so a capture whose build had not
        # started is dropped (the latest wins); how many depends on the worker's timing. Fixed: one kept
        # trial on the released screenshot, every other started trial replaced.
        skipped = counts.pop("skipped", 0)
        assert counts["kept"] == 1 and counts["replaced"] == counts["trials"] - 1 and 1 <= counts["trials"] <= 4
        assert counts["trials"] + skipped <= 4 and (counts["prefills"], counts["direct"], counts["other_body"],
                                                    counts["episode_end"]) == (1, 1, 0, 0), counts
        assert skipped == sum(1 for r in s.rows if r["kind"] == "trial_skipped")
        trials = [r for r in s.rows if r["kind"] == "trial"]
        assert [r["outcome"] for r in trials] == ["replaced"] * (counts["trials"] - 1) + ["kept"]
        assert trials[-1]["key"] == hashlib.sha256(done).hexdigest() and trials[-1]["tag"]["capture"] in (3, 4)
        kinds = [c["kind"] for c in server.chats() if c["kind"] != "prefill"]
        assert kinds == ["direct"] + ["trial"] * counts["trials"]


def test_a_refused_request_is_the_agents_to_retry():
    server = Server(by_step(Double.click), fail={1: 400})
    s = attached(server, prefill=False, speculative=False)
    assert s.agent.predict("Open the menu", {"screenshot": png((5, 5, 5), SIZE)})[0] == Double.click
    first, second = server.chats("direct")                          # the SDK raised; the agent sent it again
    assert first["body"] == second["body"] and s.session.replies == 1
    assert [(r["call"], r["source"]) for r in s.rows] == [(1, "direct"), (1, "direct")]
    s.session.close()


def test_a_trial_that_could_not_be_sent_is_a_connection_failure_for_the_sdk():
    server = Server(by_step(Double.click, Double.done), fail={2: httpx.ConnectError("connection refused")})
    s = attached(server, prefill=False)
    shot = png((5, 5, 5), SIZE)
    s.agent.predict("Open the menu", {"screenshot": png((1, 1, 1), SIZE)})
    s.hook.on_capture(frame(1, shot), "observation")               # its request (number 2) fails
    assert s.agent.predict("Open the menu", {"screenshot": shot}) == ("DONE", ["DONE"])
    assert [c["kind"] for c in server.chats()] == ["direct", "trial", "direct"]    # the SDK's retry went out directly
    assert [r["source"] for r in s.rows if r["kind"] == "reply"] == ["direct", "trial_failed", "direct"]
    s.session.close()


def test_a_failed_build_ends_the_step():
    server = Server(by_step(Double.click, Double.done))
    s = attached(server, prefill=False)
    s.agent.predict("Open the menu", {"screenshot": png((1, 1, 1), SIZE)})

    def broken(shadow, instruction, screenshot):
        raise ValueError("bad build")
    s.session.shadows.body = broken
    shot = png((5, 5, 5), SIZE)
    s.hook.on_capture(frame(1, shot), "observation")
    raises(AdapterAbort, s.agent.predict, "Open the menu", {"screenshot": shot}, match="bad build")
    assert server.kinds() == ["direct"]                             # neither retried nor answered DONE
    assert "bad build" in s.session.close()["stop_error"]


def test_close_gives_the_agent_its_own_client_back():
    server = Server(by_step(Double.click))
    agent = Double.agent()
    own = agent.llm_client = object()
    clock = Clock()
    env = Desktop(clock, png((1, 1, 1), SIZE))
    hook = EchoWaitEnv(env, clock=clock, sleep=clock.sleep)
    with PolicyClient("http://server", transport=server.transport()) as client:
        session = guiowl.attach(agent, hook, client, EPISODE)
        assert agent.llm_client is session.model and "predict" in vars(agent) and hook.on_capture is not None
        assert session.close() == dict(prefills=0, trials=0, kept=0, replaced=0, other_body=0, episode_end=0, direct=0)
        assert agent.llm_client is own and "predict" not in vars(agent) and hook.on_capture is None
        assert env.evaluate.__func__ is Desktop.evaluate
        assert not client._http.is_closed                           # the client stays the caller's


def test_official_build_agent():
    if not official.available("test_official_build_agent"):
        return
    module = official.owl_module()
    agent = guiowl.build_agent(MODEL, "http://server/v1", "k")
    assert isinstance(agent, module.OwlAgent) and type(agent).predict is module.OwlAgent.predict
    assert (agent.model, agent.history_n, agent.temperature, agent.top_p, agent.max_trajectory_length, agent.engine,
            agent.action_space, agent.observation_type) == (MODEL, 2, 0.0, 0.9, 15, "openai", "pyautogui", "screenshot")
    assert module.get_image_url is guiowl.jpeg_data_url
    assert guiowl.build_agent(MODEL, "http://server/v1", history_n=1).history_n == 1
    agent.history_conclusion.append("Clicked the button.")
    agent.history_images.append(b"image")
    agent.reset(None, vm_ip="192.0.2.2")                             # the run loop's call
    assert agent.history_conclusion == [] and agent.history_images == [] and agent.observations == []
    agent.reset(vm_ip="192.0.2.2")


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
