"""EchoWait for OSWorld's ``DesktopEnv``: the stabilizer decides when ``env.step`` returns.

    hook = EchoWaitEnv(env).install()
    ...         # run the task with the official loop and sleep_after_execution=0
    hook.close()

``install`` replaces two methods on the environment instance; OSWorld itself stays as it is:

* ``env.step(action, pause)`` executes the action through the original step without the fixed
  pause, then waits with the stabilizer and returns the released screenshot as the observation.
  After a WAIT action it sleeps ``wait_action_s`` and takes one screenshot. DONE and FAIL end the
  task at once: no wait and no screenshot, and the observation repeats the latest screenshot.
* ``env._get_obs()``: the original step asks for its observation right after it executed the
  action. Inside a step this call only marks that moment, the end of the action, from which
  every wait is measured. Outside a step (the reset, the initial observation) it is the
  original.

``on_capture(frame, purpose)``, if set, is called with every screenshot the hook takes, as soon
as it is taken; the agent adapters of this package start their speculative trials there.
``info["echowait"]`` of each step says why its screenshot was released: ``"static"``, ``"cap"``,
``"wait_action"`` or ``"terminal"``.

A step's observation carries the screenshot; its accessibility tree and terminal output are
``None``, which is what screenshot-only agents read.
"""
from __future__ import annotations

import time
from typing import Callable

from echowait.stabilizer import Frame, OnCapture, Record, Stabilizer, StabilizerConfig

TERMINAL_ACTIONS = ("DONE", "FAIL")


class EchoWaitEnv:
    """Adaptive visual stabilization inside ``DesktopEnv.step``.

    ``config`` defaults to the desktop preset. ``record`` receives the stabilizer's rows (see
    ``echowait.stabilizer``); ``clock``, ``sleep`` and ``changed`` are passed on to it.
    """

    def __init__(self, env, config: StabilizerConfig | None = None, *, on_capture: OnCapture | None = None,
                 record: Record | None = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], object] = time.sleep,
                 changed: Callable[[bytes, bytes], bool] | None = None):
        self.env = env
        self.on_capture = on_capture
        self.clock = clock
        self.stabilizer = Stabilizer(config, clock=clock, sleep=sleep, changed=changed, record=record)
        self._original_get_obs = self._original_step = None
        self._in_step = False
        self._action_end: float | None = None
        self._latest: bytes | None = None       # the screenshot of the latest observation

    def install(self) -> EchoWaitEnv:
        """Put the hook on the environment; returns the hook."""
        if self._original_step is None:
            self._original_get_obs, self._original_step = self.env._get_obs, self.env.step
            self.env._get_obs, self.env.step = self._get_obs, self._step
        return self

    def close(self) -> None:
        """Give the environment its own methods back."""
        if self._original_step is not None:
            self.env._get_obs, self.env.step = self._original_get_obs, self._original_step
            self._original_get_obs = self._original_step = None

    def _get_obs(self) -> dict:
        if not self._in_step:
            observation = self._original_get_obs()
            self._latest = observation["screenshot"]
            return observation
        self._action_end = self.clock()
        return {"screenshot": None, "accessibility_tree": None, "terminal": None,
                "instruction": self.env.instruction}

    def _step(self, action, pause=0):
        """``env.step``. ``pause`` is not used: the stabilizer does all the waiting."""
        self._in_step = True
        try:
            observation, reward, done, info = self._original_step(action, 0)
        finally:
            self._in_step = False
        if done or action in TERMINAL_ACTIONS:
            reason = "terminal"
        else:
            wait = self.stabilizer.wait_action if action == "WAIT" else self.stabilizer.wait_for_stable
            frame, reason, _ = wait(self._screenshot, self._action_end, self._report)
            self._latest = frame.image
        return {**observation, "screenshot": self._latest}, reward, done, {**info, "echowait": reason}

    def _screenshot(self) -> bytes:
        return self.env.controller.get_screenshot()

    def _report(self, frame: Frame, purpose: str) -> None:
        if self.on_capture is not None:
            self.on_capture(frame, purpose)
