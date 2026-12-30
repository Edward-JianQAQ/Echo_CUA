"""EchoWait for OSWorld's official OpenCUA agent (``mm_agents.opencua.OpenCUAAgent``).

    agent = OpenCUAAgent(...)                       # the official class with the official settings
    hook = EchoWaitEnv(env).install()
    session = attach(agent, hook, client, new_episode_id())
    try:
        lib_run_single.run_single_example_opencua(agent, env, example, max_steps, instruction, args,
                                                  result_dir, scores)     # args.sleep_after_execution = 0
    finally:
        hook.close()
        session.close()

The agent class runs unchanged: its prompt, its parsing and its retry loop. ``attach`` sets two
attributes on the agent instance, one on the environment hook and one on the environment:

* ``agent.call_llm`` sends the agent's request to the EchoTree server through ``EarlyInference``:
  the running trial answers it when their requests are equal, otherwise it goes out directly.
* ``agent.predict`` runs the official ``predict`` and then prefills what is known of the next
  prompt, unless the reply ended the task.
* ``env_hook.on_capture`` starts a speculative trial on every captured screenshot.
* ``env.evaluate`` stops the session first, so no request is open while the task is graded.

``next_request`` is how the adapter knows the request the agent would send for a screenshot
without touching the agent. The official ``predict`` builds its messages before the model call
and appends to its history only after it; so a shallow copy of the agent runs the class's own
``predict`` with a ``call_llm`` that hands the request back instead of sending it.
"""
from __future__ import annotations

import copy
import hashlib

from echowait.early_inference import ChatClient, prefill_body
from echowait.osworld._session import Session
from echowait.osworld.env import EchoWaitEnv
from echowait.stabilizer import Frame

PLACEHOLDER = b""       # stands for the screenshot that does not exist yet, in the request a prefill is cut from


class _Request(BaseException):
    """Carries a request out of ``predict``. It is no ``Exception``, so the agent's retry loop lets it pass."""

    def __init__(self, payload: dict):
        self.payload = payload


def next_request(agent, instruction: str, screenshot: bytes) -> dict:
    """The request ``agent.predict(instruction, {"screenshot": screenshot})`` would send first.

    Nothing is sent, and the agent and its history stay as they are.
    """
    shadow = copy.copy(agent)

    def hand_back(payload, model):
        raise _Request(payload)
    shadow.call_llm = hand_back
    try:
        type(agent).predict(shadow, instruction, {"screenshot": screenshot})    # the class's predict, never a wrapper
    except _Request as found:
        return found.payload
    raise RuntimeError("the agent built no request")


class OpenCUASession(Session):
    """The session of an OpenCUA agent (see ``echowait.osworld.Session``)."""

    def __init__(self, agent, env_hook: EchoWaitEnv, client: ChatClient, episode_id: str, **options):
        super().__init__(agent, env_hook, client, episode_id, **options)
        self.calls = 0                      # model calls the agent has made
        self._replace(agent, "call_llm", self._call_llm)

    def _call_llm(self, payload: dict, model: str) -> str:
        """``agent.call_llm``: the text of the model's reply to ``payload``.

        A failed request or a reply that did not finish with ``stop`` raises; the agent's own
        retry loop takes over from there.
        """
        self.calls += 1
        status, reply, info = self.early.reply(payload)
        self.record(dict(kind="reply", call=self.calls, **info))
        if status != 200 or not isinstance(reply, dict) or reply.get("cancelled"):
            raise RuntimeError(f"the model request failed: status {status}, {info}")
        choice = reply["choices"][0]
        if choice["finish_reason"] != "stop":
            raise RuntimeError(f"the model's reply ended with finish_reason {choice['finish_reason']!r}")
        return choice["message"]["content"]

    def _send_prefill(self) -> None:
        self.early.prefill(prefill_body(next_request(self.agent, self.instruction, PLACEHOLDER)))

    def _on_capture(self, frame: Frame, purpose: str) -> bool:
        if not self.speculative or self.instruction is None:
            return False
        tag = dict(call=self.calls + 1, capture=frame.index, purpose=purpose)
        body = next_request(self.agent, self.instruction, frame.image)
        return self.early.candidate(body, hashlib.sha256(frame.image).hexdigest(), tag)

    def _shutdown(self) -> None:
        self.early.close()


def attach(agent, env_hook: EchoWaitEnv, client: ChatClient, episode_id: str, *, prefill: bool = True,
           speculative: bool = True, record=None) -> OpenCUASession:
    """Start early inference for one task run of an OpenCUA agent; returns the session.

    ``client`` is the ``PolicyClient`` of the EchoTree server, ``episode_id`` a fresh id for this
    run (``echowait.new_episode_id()``). ``prefill`` and ``speculative`` switch the two mechanisms;
    with both off the agent's calls still go to the server, one direct request each. Close the
    session when the run ends.
    """
    return OpenCUASession(agent, env_hook, client, episode_id, prefill=prefill, speculative=speculative,
                          record=record)
