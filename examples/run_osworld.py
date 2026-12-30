#!/usr/bin/env python3
"""Run OSWorld tasks with EchoCUA: an official agent, the official run loop, EchoWait in between.

Start the EchoTree server first. Then, with an OSWorld checkout and its environment:

    python examples/run_osworld.py --osworld-root ~/OSWorld --model opencua-7b \\
        --server http://127.0.0.1:8000 --provider docker --domain chrome --result-dir results

The tasks come from an OSWorld task file (``{"domain": ["example id", ...]}``; by default the
checkout's ``evaluation_examples/test_all.json``), narrowed by ``--domain`` and ``--example-id``.
``examples/osworld-100.json`` lists the paper's OSWorld-100 evaluation tasks.

For each task the script builds the official agent with the official runner's settings, puts the
EchoWait hook on the environment, attaches early inference to the agent and calls the official run
loop with ``sleep_after_execution=0``: the stabilizer does all the waiting.

Results use the official runners' layout, ``<result-dir>/pyautogui/screenshot/<model>/<domain>/
<example id>/``, so OSWorld's ``show_result.py`` reads them. A task's folder gets the loop's own
files (``traj.jsonl``, ``result.txt``, the screenshots) and ``echowait.jsonl`` with one line per
EchoWait event; a task that already has its ``result.txt`` is skipped. Like the official runners,
the script works from the OSWorld checkout as its working directory.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # the echowait package of this checkout

from echowait import PolicyClient, new_episode_id  # noqa: E402
from echowait.osworld import AdapterAbort, EchoWaitEnv  # noqa: E402

SCREEN = (1920, 1080)
MAX_STEPS = {"opencua-7b": 100, "gui-owl-7b": 15}       # the defaults of the two official runners


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OSWorld tasks with EchoCUA.")
    parser.add_argument("--osworld-root", required=True, help="path of the OSWorld checkout")
    parser.add_argument("--model", required=True, choices=sorted(MAX_STEPS), help="which official agent to run")
    parser.add_argument("--server", required=True,
                        help="the EchoTree server: http://host:port, or the path of its Unix socket")
    parser.add_argument("--api-key", default=os.environ.get("ECHOTREE_API_KEY"),
                        help="the server's API key, if it has one (default: $ECHOTREE_API_KEY)")
    parser.add_argument("--served-model", help="the name the server serves the model under (default: --model)")
    parser.add_argument("--task-file", default="evaluation_examples/test_all.json",
                        help="JSON file {domain: [example ids]}: a path, or a path inside the OSWorld checkout")
    parser.add_argument("--domain", default="all", help="run only this domain of the task file")
    parser.add_argument("--example-id", help="run only this example")
    parser.add_argument("--provider", default="docker", help="the DesktopEnv provider (docker, vmware, ...)")
    parser.add_argument("--path-to-vm", help="the provider's VM image, if it needs one")
    parser.add_argument("--headless", action="store_true", help="run the VM without a window")
    parser.add_argument("--result-dir", default="results", help="where the results go (default: results)")
    parser.add_argument("--max-steps", type=int, help="step limit per task (default: the official runner's)")
    parser.add_argument("--no-prefill", action="store_true", help="switch context prefill off")
    parser.add_argument("--no-speculative", action="store_true", help="switch speculative trials off")
    args = parser.parse_args()
    args.served_model = args.served_model or args.model
    args.max_steps = args.max_steps or MAX_STEPS[args.model]
    return args


def connect(server: str, api_key: str | None) -> PolicyClient:
    if server.startswith(("http://", "https://")):
        return PolicyClient(base_url=server, api_key=api_key)
    return PolicyClient(uds=server, api_key=api_key)


def task_file(name: str, root: Path) -> Path:
    """The task file ``name``: the path itself when it exists, else the same path inside the OSWorld checkout."""
    given = Path(name).expanduser()
    return given.resolve() if given.exists() else root / given


def select_tasks(args: argparse.Namespace, listing_path: Path) -> list[tuple[str, str]]:
    listing = json.loads(listing_path.read_text(encoding="utf-8"))
    return [(domain, example_id) for domain, example_ids in listing.items() if args.domain in ("all", domain)
            for example_id in example_ids if args.example_id in (None, example_id)]


def jsonl(path: Path):
    """A ``record`` callback that appends each row to ``path`` as one JSON line. Rows arrive from
    several threads."""
    lock = threading.Lock()

    def record(row: dict) -> None:
        with lock, open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps(dict(row, time=time.time()), default=str) + "\n")
    return record


def opencua(args, env, client):
    """The official OpenCUA agent with the official runner's settings for OpenCUA-7B, its adapter, its loop."""
    import lib_run_single
    from mm_agents.opencua import OpenCUAAgent

    from echowait.osworld import opencua as adapter
    agent = OpenCUAAgent(model=args.served_model, history_type="action_history", max_steps=args.max_steps,
                         max_image_history_length=3, max_tokens=2048, top_p=0.9, temperature=0,
                         action_space="pyautogui", observation_type="screenshot", cot_level="l2", screen_size=SCREEN,
                         coordinate_type="qwen25", use_old_sys_prompt=True, password=env.client_password)
    return agent, adapter.attach, lib_run_single.run_single_example_opencua


def guiowl(args, env, client):
    """The official GUI-Owl agent with the official runner's settings, its adapter, its loop."""
    import lib_run_single

    from echowait.osworld import guiowl as adapter
    agent = adapter.build_agent(args.served_model, client.base_url + "/v1", client.api_key or "EMPTY",
                                max_trajectory_length=args.max_steps)
    return agent, adapter.attach, lib_run_single.run_single_example


AGENTS = {"opencua-7b": opencua, "gui-owl-7b": guiowl}


def run_task(args, env, client, root: Path, result_dir: Path, domain: str, example_id: str, scores: list) -> None:
    folder = result_dir / "pyautogui" / "screenshot" / args.model / domain / example_id
    if (folder / "result.txt").exists():                            # finished in an earlier run
        return
    folder.mkdir(parents=True, exist_ok=True)
    definition = root / "evaluation_examples/examples" / domain / f"{example_id}.json"
    example = json.loads(definition.read_text(encoding="utf-8"))
    record = jsonl(folder / "echowait.jsonl")
    agent, attach, run_loop = AGENTS[args.model](args, env, client)
    hook = EchoWaitEnv(env, record=record).install()
    session = attach(agent, hook, client, new_episode_id(), prefill=not args.no_prefill,
                     speculative=not args.no_speculative, record=record)
    loop_args = SimpleNamespace(sleep_after_execution=0, result_dir=str(result_dir))
    try:
        run_loop(agent, env, example, args.max_steps, example["instruction"], loop_args, str(folder), scores)
    except (Exception, AdapterAbort):                               # as the official runners: on to the next task
        traceback.print_exc()
        with contextlib.suppress(Exception):
            env.controller.end_recording(str(folder / "recording.mp4"))
    finally:
        hook.close()
        print(f"{domain}/{example_id}: early inference {session.close()}", flush=True)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = Path(args.osworld_root).expanduser().resolve()
    result_dir = Path(args.result_dir).expanduser().resolve()
    tasks = select_tasks(args, task_file(args.task_file, root))
    sys.path.insert(0, str(root))
    os.chdir(root)
    from desktop_env.desktop_env import DesktopEnv

    scores: list[float] = []
    env = DesktopEnv(provider_name=args.provider, path_to_vm=args.path_to_vm, action_space="pyautogui",
                     screen_size=SCREEN, headless=args.headless, os_type="Ubuntu", require_a11y_tree=False)
    try:
        with connect(args.server, args.api_key) as client:
            for domain, example_id in tasks:
                run_task(args, env, client, root, result_dir, domain, example_id, scores)
    finally:
        env.close()
    print(f"{len(scores)} of {len(tasks)} tasks scored, average {sum(scores) / len(scores) if scores else 0.0:.3f}")


if __name__ == "__main__":
    main()
