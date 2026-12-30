"""OSWorld's official agents and run loop, for the tests that also run on them.

Set ``OSWORLD_ROOT`` to an OSWorld checkout to switch those tests on; without it they are skipped and
the rest of the suite runs on test doubles. Packages that the official modules import but do not use on
the tested paths get stand-ins when this environment does not have them, so no extra installation is
needed.
"""
from __future__ import annotations

import contextlib
import importlib
import logging
import os
import sys
import types
from types import SimpleNamespace

OSWORLD_ROOT = os.environ.get("OSWORLD_ROOT")

# module -> the names the official modules take from it
_IMPORTED_ONLY = {
    "backoff": {"constant": None, "on_exception": lambda *args, **kwargs: (lambda function: function)},
    "google.api_core.exceptions": {name: type(name, (Exception,), {}) for name in (
        "BadRequest", "InternalServerError", "InvalidArgument", "ResourceExhausted")},
    "wrapt_timeout_decorator": {},
}
# imported at the bottom of lib_run_single for another agent's loop: always stand-ins here
_OTHER_LOOPS = {
    "mm_agents.os_symphony.utils.common_utils": {"draw_coordinates": lambda *args, **kwargs: None},
    "mm_agents.os_symphony.utils.process_context": {"set_current_result_dir": lambda *args, **kwargs: None},
}


def available(test_name: str) -> bool:
    """True when ``OSWORLD_ROOT`` is set. Otherwise the calling test is skipped: through
    ``pytest.skip`` under pytest, and by returning False (after a note) when it runs as a script."""
    if OSWORLD_ROOT:
        return True
    reason = "OSWORLD_ROOT is not set (an OSWorld checkout)"
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f"skipped {test_name}: {reason}")
    return False


def _stand_in(name: str, attributes: dict, try_real: bool) -> None:
    if try_real:
        try:
            importlib.import_module(name)
            return
        except ImportError:
            pass
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        prefix = ".".join(parts[:end])
        if prefix not in sys.modules:
            module = types.ModuleType(prefix, "stand-in for the tests")
            module.__path__ = []
            sys.modules[prefix] = module
    for key, value in attributes.items():
        setattr(sys.modules[name], key, value)


def load() -> None:
    """Make the checkout importable and put the stand-ins in place."""
    if OSWORLD_ROOT not in sys.path:
        sys.path.insert(0, OSWORLD_ROOT)
    import mm_agents  # noqa: F401  (the checkout's package, before any stand-in below it)
    for name, attributes in _IMPORTED_ONLY.items():
        _stand_in(name, attributes, try_real=True)
    for name, attributes in _OTHER_LOOPS.items():
        _stand_in(name, attributes, try_real=False)


def quiet_logger() -> logging.Logger:
    logger = logging.getLogger("echowait.tests.agent")
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger


def opencua_agent(model: str = "opencua-7b", max_steps: int = 15):
    """The official OpenCUA agent with the official runner's settings for OpenCUA-7B."""
    load()
    from mm_agents.opencua import OpenCUAAgent
    agent = OpenCUAAgent(model=model, history_type="action_history", max_steps=max_steps, max_image_history_length=3,
                         max_tokens=2048, top_p=0.9, temperature=0, action_space="pyautogui",
                         observation_type="screenshot", cot_level="l2", screen_size=(1920, 1080),
                         coordinate_type="qwen25", use_old_sys_prompt=True, password="password")
    agent.reset(quiet_logger())
    return agent


def owl_module():
    """The official GUI-Owl agent module."""
    load()
    from echowait.osworld.guiowl import oss2_stand_in
    oss2_stand_in()
    import mm_agents.owl_agent
    return mm_agents.owl_agent


@contextlib.contextmanager
def run_loop(example: dict, slept: list):
    """``lib_run_single`` with its fixed sleeps (after the reset, before the grading) collected in
    ``slept`` instead of slept; the task's log file is closed at the end."""
    load()
    import lib_run_single
    clock = lib_run_single.time
    lib_run_single.time = SimpleNamespace(sleep=slept.append)
    try:
        yield lib_run_single
    finally:
        lib_run_single.time = clock
        task_log = logging.getLogger(f"desktopenv.example.{example['id']}")
        for handler in task_log.handlers[:]:
            handler.close()
            task_log.removeHandler(handler)
