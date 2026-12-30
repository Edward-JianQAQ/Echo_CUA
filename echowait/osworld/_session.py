"""What the agent adapters share: early inference around one task run of an official agent."""
from __future__ import annotations

from typing import Callable

from echowait.early_inference import ChatClient, EarlyInference
from echowait.osworld.env import EchoWaitEnv
from echowait.stabilizer import Frame


class AdapterAbort(BaseException):
    """A failure inside an adapter that must end the task run.

    The official agents retry their model call on every ``Exception`` and the OpenAI SDK wraps
    and retries transport errors, so a failure of the adapter itself would be treated like a
    failed model call. It is raised as a ``BaseException``, which passes through both.
    """


def ends_task(result) -> bool:
    """Does this result of the agent's ``predict`` end the task (its first action is DONE or FAIL)?"""
    actions = result[1] if isinstance(result, (tuple, list)) and len(result) > 1 else None
    return bool(actions) and str(actions[0]).upper() in ("DONE", "FAIL")


class Session:
    """Early inference for one task run of one agent; an adapter's ``attach`` returns it.

    While the session is open, the agent itself runs unchanged and three things happen around it:

    * after ``agent.predict`` returns, the known part of the next prompt is prefilled, unless the
      reply ended the task (``prefill=False`` switches this off);
    * every screenshot the environment hook captures starts a speculative trial on the request
      the agent would send for it (``speculative=False`` switches this off);
    * the agent's own model call is answered by the running trial when their requests are equal,
      and is sent directly otherwise.

    ``env.evaluate`` first stops the session and closes the environment hook, so no request is
    open while the task is graded. ``record`` receives the rows of ``EarlyInference`` and one row
    per model call of the agent:

        {"kind": "reply", "call": 2, "source": "trial", "head_start_s": 1.2, "waited_s": 0.7, "tag": {...}}

    ``early.counts`` holds the tallies of the run; ``stop`` and ``close`` return a copy.
    """

    def __init__(self, agent, env_hook: EchoWaitEnv, client: ChatClient, episode_id: str, *, prefill: bool = True,
                 speculative: bool = True, record: Callable[[dict], object] | None = None):
        self.agent, self.env_hook = agent, env_hook
        self.prefill, self.speculative = bool(prefill), bool(speculative)
        self.record = record or (lambda row: None)
        self.early = EarlyInference(client, episode_id, record=record)
        self.instruction: str | None = None     # the task, as the agent's predict was last given it
        self._undo: list[Callable[[], None]] = []
        self._agent_predict, self._env_evaluate = agent.predict, env_hook.env.evaluate
        self._replace(agent, "predict", self._predict)
        self._replace(env_hook.env, "evaluate", self._evaluate)
        self._replace(env_hook, "on_capture", self._on_capture)

    def stop(self) -> dict:
        """Cancel the open trial and wait for a prefill in flight; returns the counts.

        It runs on cleanup paths, so a failure is not raised but returned as ``stop_error``.
        """
        try:
            self._shutdown()
        except (Exception, AdapterAbort) as exc:
            return dict(self.early.counts, stop_error=repr(exc))
        return dict(self.early.counts)

    def close(self) -> dict:
        """``stop``, then give the agent and the environment their own attributes back."""
        counts = self.stop()
        while self._undo:
            self._undo.pop()()
        return counts

    def _replace(self, target, name: str, value) -> None:
        """Set an instance attribute and remember how to put back what was there."""
        attributes = vars(target)
        if name in attributes:
            previous = attributes[name]
            self._undo.append(lambda: setattr(target, name, previous))
        else:
            self._undo.append(lambda: delattr(target, name))
        setattr(target, name, value)

    def _predict(self, instruction, obs, *args, **kwargs):
        self.instruction = instruction
        result = self._agent_predict(instruction, obs, *args, **kwargs)
        if self.prefill and not ends_task(result):
            self._send_prefill()
        return result

    def _evaluate(self):
        self.stop()
        self.env_hook.close()
        return self._env_evaluate()

    def _send_prefill(self) -> None:
        """Prefill what is known of the next prompt; the agent's history already holds the reply."""
        raise NotImplementedError

    def _on_capture(self, frame: Frame, purpose: str) -> bool:
        """The environment hook took a screenshot that may become the next call's observation."""
        raise NotImplementedError

    def _shutdown(self) -> None:
        raise NotImplementedError
