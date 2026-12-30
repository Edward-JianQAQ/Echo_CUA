"""Test doubles shared by the test files: a clock, a desktop, a model server and an OpenCUA-style agent.

Nothing here opens a socket, starts a VM or needs a GPU.
"""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import httpx
from PIL import Image

CAPTURE_S = 0.18        # how long one screenshot takes on the fake desktop


def raises(error, call, *args, match=None, **kwargs):
    """Assert that ``call(*args, **kwargs)`` raises ``error``, with ``match`` in its text if given;
    returns the exception."""
    try:
        call(*args, **kwargs)
    except error as caught:
        assert match is None or match in str(caught), (match, str(caught))
        return caught
    raise AssertionError(f"{error.__name__} was not raised")


def wait_for(condition, seconds: float = 10.0) -> None:
    """Poll until ``condition()`` holds."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true in time"
        time.sleep(0.002)


class Clock:
    """A clock that only moves when something sleeps or takes a screenshot."""

    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def png(colour, size=(1920, 1080), boxes=()) -> bytes:
    """A PNG screenshot of one colour; ``boxes`` are ``(box, colour)`` rectangles painted on it."""
    image = Image.new("RGB", size, colour)
    for box, fill in boxes:
        image.paste(fill, box)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class Screen:
    """What the hook uses of ``env.controller``: a screenshot shows the screen at the moment the
    capture starts and takes ``CAPTURE_S``."""

    def __init__(self, desktop: Desktop):
        self.desktop, self.shots, self.recording = desktop, [], []

    def get_screenshot(self) -> bytes:
        clock = self.desktop.clock
        self.shots.append(clock.t - self.desktop.action_at)
        image = self.desktop.screen()
        clock.t += CAPTURE_S
        return image

    def start_recording(self) -> None:
        self.recording.append("start")

    def end_recording(self, path) -> None:
        self.recording.append(Path(path).name)


class Desktop:
    """The surface of OSWorld's ``DesktopEnv`` that the run loop and the hook use.

    ``first`` is the screen before any action. ``reaction`` lists the screens a GUI action leads
    to, as ``(seconds after the action, image)``; without it the screen never changes. ``step``
    follows the official contract: (WAIT: sleep ``pause``,) execute, sleep ``pause``, then
    ``self._get_obs()``.
    """

    def __init__(self, clock: Clock, first: bytes, reaction=None):
        self.clock, self.reaction = clock, reaction
        self.script, self.action_at = [(0.0, first)], clock.t - 1000.0
        self.controller = Screen(self)
        self.instruction, self.vm_ip = None, "192.0.2.9"
        self.actions, self.pauses, self.evaluations = [], [], 0

    def screen(self) -> bytes:
        since = self.clock.t - self.action_at
        return [image for at, image in self.script if at <= since][-1]

    def reset(self, task_config=None):
        self.instruction = task_config["instruction"]
        return self._get_obs()

    def _get_obs(self) -> dict:
        return {"screenshot": self.controller.get_screenshot(), "accessibility_tree": None, "terminal": None,
                "instruction": self.instruction}

    def step(self, action, pause=2):
        if action == "WAIT":
            self.clock.sleep(pause)
        self.actions.append(action)
        self.pauses.append(pause)
        done = action in ("DONE", "FAIL")
        if action not in ("WAIT", "DONE", "FAIL"):
            self.action_at = self.clock.t
            if self.reaction is not None:
                self.script = list(self.reaction)
        self.clock.sleep(pause)
        return self._get_obs(), 0, done, {}

    def evaluate(self) -> float:
        self.evaluations += 1
        return 1.0


def run_loop(agent, env, example: dict, max_steps: int = 15) -> float:
    """A run loop with the call order of OSWorld's: reset, the initial observation, then
    predict and step until the task is done, then the grading."""
    env.reset(task_config=example)
    obs = env._get_obs()
    done, step = False, 0
    while not done and step < max_steps:
        actions = agent.predict(example["instruction"], obs)[1]
        for action in actions:
            obs, _, done, info = env.step(action, 0)
            assert isinstance(obs["screenshot"], bytes) and json.dumps(info)
            if done:
                break
        step += 1
    return env.evaluate()


def completion(text: str, model: str = "m", n: int = 0) -> dict:
    """A chat-completion object as an OpenAI-compatible server returns it."""
    return {"id": f"chatcmpl-{n}", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050}}


class Server:
    """The EchoTree server's HTTP contract, as an ``httpx.MockTransport`` handler.

    ``answer(body)`` gives the reply text of a chat request. A request with the speculative header
    is a trial: while ``hold`` is set it runs until ``finish`` is set or its token is cancelled,
    and a cancelled trial answers ``{"cancelled": true, ...}``. ``requests`` lists what arrived:
    ``kind`` is ``"trial"``, ``"direct"`` (episode header only), ``"prefill"`` (neither header)
    or ``"cancel"``; a chat entry gets its ``outcome`` (``"done"`` or ``"cancelled"``) when it ends.
    ``forgotten`` lists the episodes whose end was announced.
    ``fail`` maps the number of a request (1 for the first) to the HTTP status it gets, or to an
    exception that the connection raises.
    """

    def __init__(self, answer, hold: bool = False, fail: dict | None = None):
        self.answer, self.fail = answer, dict(fail or {})
        self.finish = threading.Event()
        if not hold:
            self.finish.set()
        self.lock, self.requests, self.cancelled, self.forgotten = threading.Lock(), [], set(), []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def kinds(self) -> list[str]:
        return [r["kind"] for r in self.requests]

    def chats(self, kind: str | None = None) -> list[dict]:
        return [r for r in self.requests if r["kind"] != "cancel" and kind in (None, r["kind"])]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/v1/echotree/cancel"):
            with self.lock:
                self.requests.append(dict(kind="cancel", token=body["speculative"]))
                self.cancelled.add(body["speculative"])
            return httpx.Response(200, json={"cancelled": body["speculative"]})
        if request.url.path.endswith("/v1/echotree/forget"):
            with self.lock:
                self.forgotten.append(body["episode"])
            return httpx.Response(200, json={"forgotten": body["episode"]})
        assert request.method == "POST" and request.url.path.endswith("/v1/chat/completions"), request.url
        token, episode = request.headers.get("x-echotree-speculative"), request.headers.get("x-echotree-episode")
        entry = dict(kind="trial" if token else "direct" if episode else "prefill", body=body, token=token,
                     episode=episode, authorization=request.headers.get("authorization"), outcome=None)
        with self.lock:
            self.requests.append(entry)
            number = len(self.requests)
            status = self.fail.pop(number, 200)
        if isinstance(status, Exception):
            entry["outcome"] = "failed"
            raise status
        if token:
            while not self.finish.wait(0.002):
                if token in self.cancelled:
                    entry["outcome"] = "cancelled"
                    return httpx.Response(200, json={"cancelled": True, "speculative": token, "kept_tokens": 7})
        entry["outcome"] = "done"
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "scripted failure", "type": "server_error"}},
                                  headers={"x-request-id": f"r{number}"})
        answer = self.answer(body)                      # the reply text, or a whole completion object
        if not isinstance(answer, dict):
            answer = completion(answer, body.get("model", "m"), number)
        return httpx.Response(200, json=answer, headers={"x-request-id": f"r{number}"})


class OpenCUAStyleAgent:
    """An agent with the structure of OSWorld's OpenCUA agent, as far as the adapter relies on it:
    ``predict`` builds its messages from the history, calls ``call_llm`` inside a retry loop that
    catches ``Exception``, and appends to the history only afterwards."""

    def __init__(self, model: str = "m", max_steps: int = 15):
        self.model, self.max_steps = model, max_steps
        self.observations, self.actions, self.cots = [], [], []
        self.sent = 0

    def reset(self, _logger=None) -> None:
        self.observations, self.actions, self.cots = [], [], []

    def predict(self, instruction, obs, **kwargs):
        messages = [dict(role="system", content="You control a computer.")]
        for seen, action in zip(self.observations, self.actions):
            messages += [dict(role="user", content=[dict(type="image_url", image_url=dict(url=_url(seen)))]),
                         dict(role="assistant", content=action)]
        messages.append(dict(role="user", content=[dict(type="image_url", image_url=dict(url=_url(obs))),
                                                   dict(type="text", text=instruction)]))
        response = None
        for retry in range(5):
            try:
                response = self.call_llm(dict(model=self.model, messages=messages, max_tokens=2048, top_p=0.9,
                                              temperature=0 if retry == 0 else 0.2), self.model)
                break
            except Exception:
                if retry == 4:
                    return "no reply", ["FAIL"], {}
        self.observations.append(obs)
        self.actions.append(response)
        self.cots.append({"action": response})
        actions = [response] if response in ("DONE", "FAIL", "WAIT") else [f"pyautogui.click({len(self.actions)}, 1)"]
        if len(self.actions) >= self.max_steps and actions != ["DONE"]:
            actions = ["FAIL"]
        return response, actions, {"action": response}

    def call_llm(self, payload, model):
        self.sent += 1
        return f"reply {self.sent}"


def _url(obs: dict) -> str:
    shot = obs["screenshot"]
    return "data:image/png;base64," + (shot.decode("latin-1") if isinstance(shot, bytes) else str(shot))


def screenshot_of(body: dict) -> str:
    """The screenshot of a request's final user message, as the agents above encode it (for
    naming requests in assertions)."""
    last = body["messages"][-1]
    for part in reversed(last["content"]) if isinstance(last.get("content"), list) else ():
        if part.get("type") == "image_url":
            return part["image_url"]["url"].split(",", 1)[1]
    return ""
