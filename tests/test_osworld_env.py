"""The environment hook (``echowait.osworld.EchoWaitEnv``) on a fake desktop with a fake clock, and the task
selection of ``examples/run_osworld.py``.

Run: ``python tests/test_osworld_env.py`` or ``pytest tests/test_osworld_env.py``.
"""
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

TESTS = Path(__file__).resolve().parent
EXAMPLES = TESTS.parent / "examples"
sys.path[:0] = [str(TESTS.parent), str(TESTS)]      # the package, and the helper modules next to this file

from echowait import StabilizerConfig  # noqa: E402
from echowait.osworld import EchoWaitEnv  # noqa: E402
from echowait_fakes import CAPTURE_S, Clock, Desktop, png, run_loop  # noqa: E402

CLICK = "pyautogui.click(292, 450)"
LOADS = [(0.0, b"loading"), (0.8, b"half"), (1.4, b"done")]       # what a click leads to on the fake desktop


def desktop(reaction=None, first=b"start", **kw):
    clock = Clock()
    env = Desktop(clock, first, reaction)
    rows = []
    kw.setdefault("changed", lambda a, b: a != b)                   # byte labels stand for screens
    hook = EchoWaitEnv(env, clock=clock, sleep=clock.sleep, record=rows.append, **kw).install()
    return clock, env, hook, rows


def since_action(clock, env):
    return round(clock.t - env.action_at, 6)


def test_outside_a_step_the_observation_is_the_original():
    clock, env, hook, rows = desktop()
    assert env.reset(task_config={"instruction": "Open the menu"})["screenshot"] == b"start"
    obs = env._get_obs()
    assert obs == {"screenshot": b"start", "accessibility_tree": None, "terminal": None, "instruction": "Open the menu"}
    assert rows == [] and hook.stabilizer.captures == 0 and len(env.controller.shots) == 2


def test_a_step_returns_the_screenshot_the_stabilizer_released():
    clock, env, hook, rows = desktop(LOADS)
    env.reset(task_config={"instruction": "Open the menu"})
    before = len(env.controller.shots)
    obs, reward, done, info = env.step(CLICK, 5)
    assert obs == {"screenshot": b"done", "accessibility_tree": None, "terminal": None, "instruction": "Open the menu"}
    assert (reward, done, info) == (0, False, {"echowait": "static"})
    assert [round(s, 6) for s in env.controller.shots[before:]] == [0.5, 1.18, 1.86, 2.54]
    assert since_action(clock, env) == 2.72 and env.actions == [CLICK]
    assert env.pauses == [0]                                        # the fixed pause is gone: the stabilizer waits
    assert [(r["kind"], r.get("purpose", r.get("reason"))) for r in rows] == [
        ("capture", "observation"), ("capture", "recheck"), ("capture", "recheck"), ("capture", "recheck"),
        ("release", "static")]
    assert rows[-1]["captures"] == [1, 2, 3, 4] and round(rows[-1]["wait_s"], 6) == 2.72


def test_a_static_screen_costs_two_captures():
    clock, env, hook, rows = desktop()
    env._get_obs()
    obs, _, _, info = env.step(CLICK)
    assert obs["screenshot"] == b"start" and info["echowait"] == "static" and since_action(clock, env) == 1.36


def test_a_screen_that_keeps_changing_is_released_at_the_timeout():
    clock, env, hook, rows = desktop(changed=lambda a, b: True)
    env._get_obs()
    obs, _, done, info = env.step(CLICK)
    assert info["echowait"] == "cap" and not done
    assert hook.stabilizer.captures == 14 and since_action(clock, env) == 9.52


def test_a_wait_action_sleeps_and_takes_one_screenshot():
    clock, env, hook, rows = desktop(LOADS)
    env._get_obs()
    env.step(CLICK)
    del rows[:]
    start = clock.t
    obs, _, done, info = env.step("WAIT", 5)
    assert info["echowait"] == "wait_action" and not done and obs["screenshot"] == b"done"
    assert [r["kind"] for r in rows] == ["capture", "release"] and round(rows[0]["after_action_s"], 6) == 2.0
    assert round(clock.t - start, 6) == round(2.0 + CAPTURE_S, 6) and env.pauses == [0, 0]


def test_done_and_fail_take_no_screenshot():
    for final in ("DONE", "FAIL"):
        clock, env, hook, rows = desktop(LOADS)
        env._get_obs()
        env.step(CLICK)
        captures, now = hook.stabilizer.captures, clock.t
        obs, _, done, info = env.step(final)
        assert done and info == {"echowait": "terminal"}
        assert obs["screenshot"] == b"done"                         # the latest screenshot again
        assert hook.stabilizer.captures == captures and clock.t == now
    clock, env, hook, rows = desktop()
    env.reset(task_config={"instruction": "Nothing to do"})
    obs, _, done, _ = env.step("DONE")                              # DONE as the first action: the initial screenshot
    assert done and obs["screenshot"] == b"start" and rows == []


def test_on_capture_reports_every_screenshot_of_a_step():
    clock, env, hook, rows = desktop(LOADS)
    seen = []
    hook.on_capture = lambda frame, purpose: seen.append((frame.index, purpose, frame.image))
    env._get_obs()                                                  # not a capture of the hook
    env.step(CLICK)
    env.step("WAIT")
    env.step("DONE")
    assert seen == [(1, "observation", b"loading"), (2, "recheck", b"half"), (3, "recheck", b"done"),
                    (4, "recheck", b"done"), (5, "observation", b"done")]


def test_close_gives_the_environment_its_methods_back():
    clock, env, hook, rows = desktop()
    assert hook.install() is hook                                   # installing twice changes nothing
    assert env.step.__func__ is not Desktop.step and env._get_obs.__func__ is not Desktop._get_obs
    hook.close()
    hook.close()
    assert env.step.__func__ is Desktop.step and env._get_obs.__func__ is Desktop._get_obs
    env._get_obs()
    obs, _, _, info = env.step(CLICK, 2)
    assert info == {} and env.pauses == [2] and hook.stabilizer.captures == 0
    hook.install()
    assert env.step(CLICK)[3] == {"echowait": "static"}
    hook.close()


def test_the_pixel_rule_runs_on_the_desktops_screenshots():
    grey = (200, 200, 200)
    page = [((300, 300, 900, 900), (10, 10, 10))]
    banner = [((800, 40, 1200, 100), (0, 0, 0))]
    old, new, notified = png(grey), png(grey, boxes=page), png(grey, boxes=page + banner)
    clock, env, hook, rows = desktop([(0.0, old), (0.6, new), (1.3, notified)], first=old, changed=None)
    env._get_obs()
    obs, _, _, info = env.step(CLICK)
    # the page changed between captures 1 and 2; between 2 and 3 only the notification banner did
    assert info["echowait"] == "static" and obs["screenshot"] == notified and hook.stabilizer.captures == 3


def test_another_screen_brings_its_own_config():
    config = StabilizerConfig(first_capture_delay_s=1.0, capture_interval_s=0.25, wait_action_s=0.5)
    clock, env, hook, rows = desktop(config=config)
    env._get_obs()
    env.step(CLICK)
    assert since_action(clock, env) == round(1.0 + CAPTURE_S + 0.25 + CAPTURE_S, 6)
    start = clock.t
    env.step("WAIT")
    assert round(clock.t - start, 6) == round(0.5 + CAPTURE_S, 6)


def test_the_run_loop_sees_the_initial_screen_and_then_every_release():
    clock, env, hook, rows = desktop(LOADS)
    seen = []

    class Agent:
        def predict(self, instruction, obs):
            seen.append(obs["screenshot"])
            return "reply", [[CLICK], ["WAIT"], [CLICK, CLICK], ["DONE"]][len(seen) - 1]
    assert run_loop(Agent(), env, {"instruction": "Open the menu"}) == 1.0
    assert seen == [b"start", b"done", b"done", b"done"] and env.actions == [CLICK, "WAIT", CLICK, CLICK, "DONE"]
    assert [r["reason"] for r in rows if r["kind"] == "release"] == ["static", "wait_action", "static", "static"]
    assert [r["index"] for r in rows if r["kind"] == "capture"] == list(range(1, 14))   # 4 + 1 + 4 + 4 captures
    hook.close()


def runner_module():
    """``examples/run_osworld.py`` as a module (its OSWorld imports happen inside ``main``)."""
    spec = importlib.util.spec_from_file_location("run_osworld_example", EXAMPLES / "run_osworld.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_osworld_100_task_file():
    listing = json.loads((EXAMPLES / "osworld-100.json").read_text(encoding="utf-8"))
    ids = [example_id for example_ids in listing.values() for example_id in example_ids]
    assert len(listing) == 10 and len(ids) == 100 == len(set(ids))
    assert all(re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", example_id) for example_id in ids)
    root = os.environ.get("OSWORLD_ROOT")
    if root:                                # with an OSWorld checkout: every listed task is defined there
        examples = Path(root) / "evaluation_examples" / "examples"
        assert all((examples / domain / f"{example_id}.json").is_file()
                   for domain, example_ids in listing.items() for example_id in example_ids)


def test_the_runner_takes_a_task_file_from_here_or_from_the_checkout():
    runner = runner_module()
    shipped = EXAMPLES / "osworld-100.json"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "OSWorld"
        (root / "evaluation_examples").mkdir(parents=True)
        inside = root / "evaluation_examples" / "test_all.json"
        inside.write_text(json.dumps({"chrome": ["a", "b"], "os": ["c"]}), encoding="utf-8")
        assert runner.task_file(str(shipped), root) == shipped.resolve()            # a path that exists as given
        assert runner.task_file("evaluation_examples/test_all.json", root) == inside     # else inside the checkout

        def select(path, domain="all", example_id=None):
            return runner.select_tasks(SimpleNamespace(domain=domain, example_id=example_id), path)
        assert select(inside) == [("chrome", "a"), ("chrome", "b"), ("os", "c")]
        assert select(inside, domain="os") == [("os", "c")] and select(inside, example_id="b") == [("chrome", "b")]
        assert len(select(shipped)) == 100 and {domain for domain, _ in select(shipped, domain="chrome")} == {"chrome"}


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
