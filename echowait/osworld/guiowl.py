"""EchoWait for OSWorld's official GUI-Owl agent (``mm_agents.owl_agent.OwlAgent``).

    agent = build_agent("gui-owl-7b", client.base_url + "/v1")      # the official class and settings
    hook = EchoWaitEnv(env).install()
    session = attach(agent, hook, client, new_episode_id())
    try:
        lib_run_single.run_single_example(agent, env, example, 15, instruction, args, result_dir,
                                          scores)                     # args.sleep_after_execution = 0
    finally:
        hook.close()
        session.close()

The agent class runs unchanged: its prompt (one conclusion line per earlier step, the previous
screenshot and the current one), its parsing and its retries. What the adapter puts around it:

* **Inline images.** The agent re-encodes every screenshot as JPEG, uploads it to an object store
  and sends the link. ``use_inline_jpeg`` makes it send the same JPEG bytes inline, as a ``data:``
  URL, so a local model server needs no upload service. ``oss2_stand_in`` lets the agent module
  import where the object store's SDK is not installed.
* **Greedy requests.** The agent puts ``repetition_penalty=1.05`` into every request. EchoTree
  drafts for plain greedy decoding, so the adapter sends ``repetition_penalty: 1.0`` instead
  (``shape``); the rest of each request is the agent's.
* **Transport.** The agent calls the model through the OpenAI SDK. ``attach`` gives it an SDK
  client, with the SDK's own retries and timeouts, whose HTTP transport (``EarlyTransport``)
  answers each chat request through ``EarlyInference`` and hands the server's status, headers and
  body to the SDK as they came.
* **Shadow requests.** ``ShadowBuilder`` builds the request the agent would send for a screenshot
  on a copy of the agent that has its own history lists, through the same SDK serializer as the
  real call, so equal inputs give equal request bodies.
* **Worker thread.** A request build decodes and re-encodes two screenshots, and the stabilizer
  should not wait for that. ``Builder`` runs the builds on one worker thread; when screenshots
  arrive faster than builds finish, the latest screenshot wins. The step's own request first
  waits for the queue, so the trial on the released screenshot exists before it is decided
  whether to keep it.
* **The run loop.** ``build_agent`` constructs the agent with the official runner's settings and
  lets ``agent.reset`` accept the ``vm_ip`` argument of ``lib_run_single.run_single_example``.
"""
from __future__ import annotations

import base64
import collections
import copy
import hashlib
import io
import json
import sys
import threading
import time
import types
from types import FunctionType, SimpleNamespace
from typing import Callable

import httpx
import openai
from PIL import Image

from echowait.client import CHAT_PATH, PolicyClient
from echowait.osworld._session import AdapterAbort, Session
from echowait.osworld.env import EchoWaitEnv
from echowait.stabilizer import Frame

REPETITION_PENALTY = 1.0
# The official runner's agent settings: two screenshots per request, temperature 0, 15 steps.
OFFICIAL_SETTINGS = dict(history_n=2, action_space="pyautogui", observation_type="screenshot", top_p=0.9,
                         temperature=0.0, engine="openai", max_trajectory_length=15)
HISTORY = ("thoughts", "actions", "observations", "history_images", "history_responses", "history_conclusion")
CURRENT_SCREENSHOT = {"type": "text", "text": "Current screenshot:\n"}      # the label before the newest image
_FRAMING_HEADERS = ("content-length", "content-encoding", "transfer-encoding")


# ---- the agent: construction, inline images, request shaping ----------------------------------

def oss2_stand_in() -> bool:
    """Make ``import oss2`` work where the object store's SDK is not installed.

    The agent module imports the SDK at its top and uses it only to upload screenshots, which
    ``use_inline_jpeg`` replaces; the stand-in refuses every use. Returns True when the stand-in
    is in place and False when the real SDK is.
    """
    module = sys.modules.get("oss2")
    if module is not None:
        return bool(getattr(module, "_echowait_stand_in", False))
    try:
        import oss2  # noqa: F401
        return False
    except ImportError:
        pass

    def refuse(*args, **kwargs):
        raise RuntimeError("oss2 stand-in: EchoWait sends every screenshot inline, nothing is uploaded")
    stub = types.ModuleType("oss2", "stand-in for the object store SDK: EchoWait uploads nothing")
    stub.Auth = stub.Bucket = refuse
    stub._echowait_stand_in = True
    sys.modules["oss2"] = stub
    return True


def official_jpeg(base64_png: str) -> bytes:
    """The JPEG bytes the agent would upload for a screenshot it encoded as PNG: the PNG decoded,
    converted to RGB when it is not, saved as JPEG with Pillow's defaults."""
    out = io.BytesIO()
    with Image.open(io.BytesIO(base64.b64decode(base64_png))) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(out, format="JPEG")
    return out.getvalue()


def jpeg_data_url(base64_png: str) -> str:
    """Stands in for the agent module's ``get_image_url``: the same JPEG, inline."""
    return "data:image/jpeg;base64," + base64.b64encode(official_jpeg(base64_png)).decode("ascii")


def use_inline_jpeg(agent_class) -> None:
    """Point ``get_image_url`` in the module of ``agent_class.predict`` at ``jpeg_data_url``."""
    agent_class.predict.__globals__["get_image_url"] = jpeg_data_url


def build_agent(model: str, api_url: str, api_key: str = "EMPTY", **settings):
    """The official ``OwlAgent`` with the official runner's settings, sending its images inline.

    ``model`` is the name the server serves the model under and ``api_url`` its OpenAI-style base
    URL. ``settings`` override ``OFFICIAL_SETTINGS``. The OSWorld checkout must be importable.
    """
    oss2_stand_in()
    from mm_agents.owl_agent import OwlAgent

    agent = OwlAgent(model=model, api_url=api_url, api_key=api_key, **{**OFFICIAL_SETTINGS, **settings})
    use_inline_jpeg(OwlAgent)

    def reset(runtime_logger=None, vm_ip=None, **_ignored):
        return OwlAgent.reset(agent, runtime_logger)
    agent.reset = reset
    return agent


def shape(arguments: dict) -> dict:
    """The SDK arguments of one model call of the agent, with ``repetition_penalty`` 1.0."""
    return dict(arguments, extra_body=dict(arguments.get("extra_body") or {}, repetition_penalty=REPETITION_PENALTY))


class ModelClient:
    """Stands in for the agent's ``llm_client``: an OpenAI SDK client over ``transport`` whose
    ``chat.completions.create`` applies ``shape`` to the agent's arguments."""

    def __init__(self, base_url: str, api_key: str, transport: httpx.BaseTransport):
        self.sdk = openai.OpenAI(base_url=base_url, api_key=api_key, http_client=httpx.Client(transport=transport))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **arguments):
        return self.sdk.chat.completions.create(**shape(arguments))

    def close(self) -> None:
        self.sdk.close()


# ---- the request the agent would send -----------------------------------------------------------

class _Captured(BaseException):
    """Carries a serialized request out of the SDK and the agent's retry loop (both catch ``Exception``)."""

    def __init__(self, body: dict):
        self.body = body


class _Prepared(str):
    """What ``pil_to_base64`` returns inside a shadow build: an empty string that carries the image
    ``predict`` prepared. ``predict`` only passes it on to ``get_image_url``."""

    image = None


def _prepared(image) -> _Prepared:
    marker = _Prepared("")
    marker.image = image
    return marker


def _jpeg_url(prepared: _Prepared) -> str:
    """The data URL ``jpeg_data_url`` gives for that image's PNG, encoded once: the image (as RGB)
    saved as JPEG with Pillow's defaults."""
    if not isinstance(prepared, _Prepared):
        raise RuntimeError("the shadow's get_image_url got a PNG string, not the image predict prepared")
    image = prepared.image if prepared.image.mode == "RGB" else prepared.image.convert("RGB")
    out = io.BytesIO()
    image.save(out, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def direct_jpeg_predict(agent_class) -> Callable:
    """``agent_class.predict``'s own code over a copy of its module namespace in which the two image
    functions take a direct path.

    The agent's own call encodes each prepared image as PNG, decodes it and encodes the JPEG. PNG is
    lossless, so encoding the prepared image to JPEG at once gives the same bytes in a fraction of
    the time. The module itself is not changed.
    """
    predict = agent_class.predict
    namespace = dict(predict.__globals__, pil_to_base64=_prepared, get_image_url=_jpeg_url)
    return FunctionType(predict.__code__, namespace, predict.__name__, predict.__defaults__, predict.__closure__)


class ShadowBuilder:
    """Builds request bodies on a shadow of the agent.

    The official ``predict`` appends to its history before it calls the model. ``snapshot(agent)``
    therefore copies the agent together with its history lists; it is cheap and is taken at the
    moment a request is asked for. ``body(shadow, instruction, screenshot)`` runs the official
    ``predict`` code on the shadow (``direct_jpeg_predict``, made at the first build) with a client
    that serializes the request through the SDK and hands it back instead of sending it.
    """

    def __init__(self):
        def keep(request: httpx.Request):
            raise _Captured(json.loads(request.content))
        self.client = ModelClient("http://localhost/v1", "EMPTY", httpx.MockTransport(keep))
        self.predict: Callable | None = None

    @staticmethod
    def snapshot(agent):
        shadow = copy.copy(agent)
        for name in HISTORY:
            setattr(shadow, name, list(getattr(agent, name)))
        return shadow

    def body(self, shadow, instruction: str, screenshot: bytes) -> dict:
        shadow.llm_client = self.client
        if self.predict is None:
            self.predict = direct_jpeg_predict(type(shadow))
        try:
            self.predict(shadow, instruction, {"screenshot": screenshot})
        except _Captured as found:
            return found.body
        raise RuntimeError("the agent built no request")

    def close(self) -> None:
        self.client.close()


def prefill_body(body: dict) -> dict | None:
    """The prefill request of a step's request: its prompt without the current screenshot's two
    content parts (the label and the image), one token at temperature 0.

    ``None`` when the request has no earlier step to prefill (a task's first call) or does not
    have the agent's shape.
    """
    messages = body["messages"]
    if len(messages) != 2 or messages[-1].get("role") != "user":
        return None
    content = messages[-1].get("content")
    if (not isinstance(content, list) or len(content) < 5 or content[-2] != CURRENT_SCREENSHOT
            or (content[-1] or {}).get("type") != "image_url"):
        return None
    user = dict(messages[-1], content=content[:-2])
    prefill = dict(model=body["model"], messages=[messages[0], user], max_tokens=1, temperature=0)
    if body.get("top_p") is not None:
        prefill["top_p"] = body["top_p"]
    return prefill


# ---- the worker thread ------------------------------------------------------------------------------

class Builder:
    """One worker thread that runs request builds in order.

    A capture's build that has not started yet is dropped when a newer capture's build is queued:
    the latest screenshot wins, and ``on_skip(tag)`` hears of each drop. Other builds (prefills)
    are never dropped. ``drain()`` waits until every queued build has run and raises the first
    failure as ``AdapterAbort``.
    """

    def __init__(self, on_skip: Callable[[dict], object] | None = None):
        self.on_skip = on_skip
        self._wake = threading.Condition()
        self._jobs: collections.deque = collections.deque()      # (build, capture tag or None)
        self._busy, self._closed = False, False
        self._failure: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="echowait-builder", daemon=True)
        self._thread.start()

    def submit(self, build: Callable[[], object], capture_tag: dict | None = None) -> None:
        dropped = []
        with self._wake:
            if self._closed:
                return
            if capture_tag is not None:
                dropped = [job for job in self._jobs if job[1] is not None]
                self._jobs = collections.deque(job for job in self._jobs if job[1] is None)
            self._jobs.append((build, capture_tag))
            self._wake.notify_all()
        for _, tag in dropped:
            if self.on_skip is not None:
                self.on_skip(tag)

    def _run(self) -> None:
        while True:
            with self._wake:
                while not self._jobs and not self._closed:
                    self._wake.wait()
                if not self._jobs:
                    return
                build, _ = self._jobs.popleft()
                self._busy = True
            try:
                if self._failure is None:
                    build()
            except BaseException as exc:        # kept, and raised by drain() on the caller's thread
                self._failure = exc
            finally:
                with self._wake:
                    self._busy = False
                    self._wake.notify_all()

    def drain(self) -> None:
        with self._wake:
            while self._jobs or self._busy:
                self._wake.wait()
        if self._failure is not None:
            raise AdapterAbort(f"a queued build failed: {self._failure!r}")

    def close(self, timeout: float = 60.0) -> None:
        with self._wake:
            if self._closed:
                return
            self._closed = True
            self._wake.notify_all()
        self._thread.join(timeout)


# ---- the session ------------------------------------------------------------------------------------

class EarlyTransport(httpx.BaseTransport):
    """The HTTP transport under the agent's SDK client.

    A chat-completions POST is answered through the session: by the running trial when its request
    body is the same, by a direct request otherwise. The SDK gets the server's status, headers and
    body as they came (only the framing headers are left to ``httpx``). A request that could not
    be sent raises ``httpx.ConnectError``, which the SDK treats like any connection failure. Every
    other request goes to ``inner`` as it is; ``inner`` belongs to the ``PolicyClient``.
    """

    def __init__(self, inner: httpx.BaseTransport, session: GUIOwlSession):
        self.inner, self.session = inner, session

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith(CHAT_PATH):
            return self.inner.handle_request(request)
        status, reply, info = self.session.answer(json.loads(request.content))
        http = getattr(reply, "http", None)
        if status is None or http is None:
            raise httpx.ConnectError(f"the model request failed: {(reply or {}).get('error')}", request=request)
        if status == 200 and reply.get("cancelled"):
            raise AdapterAbort(f"the step's reply came back cancelled: {info}")
        headers = [(name, value) for name, value in http.headers.multi_items()
                   if name.lower() not in _FRAMING_HEADERS]
        return httpx.Response(status, headers=headers, content=http.content, request=request)


class GUIOwlSession(Session):
    """The session of a GUI-Owl agent (see ``echowait.osworld.Session``).

    Its ``reply`` rows add ``drain_s``, the wait for queued request builds. A capture whose build a
    newer capture overtook gets no trial; it is counted as ``skipped`` and recorded as
    ``{"kind": "trial_skipped", "tag": {...}}``.
    """

    def __init__(self, agent, env_hook: EchoWaitEnv, client: PolicyClient, episode_id: str, **options):
        super().__init__(agent, env_hook, client, episode_id, **options)
        self.replies = 0                    # model replies the agent has received
        self.shadows = ShadowBuilder()
        self.builder = Builder(on_skip=self._skipped)
        self._shut = False
        use_inline_jpeg(type(agent))
        self.model = ModelClient(client.base_url + "/v1", client.api_key or "EMPTY",
                                 EarlyTransport(client.transport, self))
        self._replace(agent, "llm_client", self.model)

    def answer(self, body: dict) -> tuple[int | None, dict, dict]:
        """``(status, json, info)`` for the step's request, after every queued build has run."""
        started = time.monotonic()
        self.builder.drain()
        drain_s = time.monotonic() - started
        status, reply, info = self.early.reply(body)
        info = dict(info, drain_s=drain_s)
        self.record(dict(kind="reply", call=self.replies + 1, **info))
        if status == 200 and not reply.get("cancelled"):
            self.replies += 1
        return status, reply, info

    def close(self) -> dict:
        counts = super().close()
        self.model.close()
        return counts

    def _skipped(self, tag: dict) -> None:
        self.early.counts["skipped"] = self.early.counts.get("skipped", 0) + 1
        self.record(dict(kind="trial_skipped", tag=tag))

    def _send_prefill(self) -> None:
        # The shadow gets the step's own screenshot as its newest image (the agent opens every image of
        # its history, so there has to be one); prefill_body cuts that part off again.
        shadow, instruction = self.shadows.snapshot(self.agent), self.instruction
        screenshot = self.agent.history_images[-1]

        def build():
            self.early.prefill(prefill_body(self.shadows.body(shadow, instruction, screenshot)))
        self.builder.submit(build)

    def _on_capture(self, frame: Frame, purpose: str) -> bool:
        if not self.speculative or self.instruction is None:
            return False
        shadow, instruction, image = self.shadows.snapshot(self.agent), self.instruction, frame.image
        tag = dict(call=self.replies + 1, capture=frame.index, purpose=purpose)

        def build():
            self.early.candidate(self.shadows.body(shadow, instruction, image), hashlib.sha256(image).hexdigest(), tag)
        self.builder.submit(build, capture_tag=tag)
        return True

    def _shutdown(self) -> None:
        if self._shut:
            return
        self._shut = True
        try:
            self.builder.drain()
        finally:
            self.early.close()
            self.builder.close()
            self.shadows.close()


def attach(agent, env_hook: EchoWaitEnv, client: PolicyClient, episode_id: str, *, prefill: bool = True,
           speculative: bool = True, record=None) -> GUIOwlSession:
    """Start early inference for one task run of a GUI-Owl agent; returns the session.

    ``client`` is the ``PolicyClient`` of the EchoTree server, ``episode_id`` a fresh id for this
    run (``echowait.new_episode_id()``). The agent's ``llm_client`` becomes an SDK client on the
    session's transport, and its screenshots go out as inline JPEG with ``repetition_penalty`` 1.0.
    ``prefill`` and ``speculative`` switch the two mechanisms; with both off every call is one
    direct request. Close the session when the run ends.
    """
    return GUIOwlSession(agent, env_hook, client, episode_id, prefill=prefill, speculative=speculative,
                         record=record)
