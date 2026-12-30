"""Run the EchoTree server: an OpenAI-compatible chat-completions server on vLLM with EchoTree decoding.

    python -m echotree.server --config configs/server-opencua-7b.yaml --port 8000

Then point any OpenAI-compatible client at ``http://127.0.0.1:8000/v1`` and send the header
``X-EchoTree-Episode: <task-run id>`` with every call of one task run.

``--max-num-seqs B`` lets ``B`` requests share each verification pass (several agents on one server).
The compiled kernels are cached in ``--cache-dir`` (default ``~/.cache/echocua``), so a restart is fast.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m echotree.server", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="server YAML, e.g. configs/server-opencua-7b.yaml")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="TCP port (default 8000 unless --uds is given)")
    parser.add_argument("--uds", help="also (or instead) listen on this Unix socket path")
    parser.add_argument("--api-key", default=os.environ.get("ECHOTREE_API_KEY"),
                        help="require 'Authorization: Bearer <key>' (default: $ECHOTREE_API_KEY; none = open)")
    parser.add_argument("--gpu", help="GPU index: sets CUDA_VISIBLE_DEVICES (and CUDA_DEVICE_ORDER=PCI_BUS_ID)")
    parser.add_argument("--model", help="local path or Hugging Face id of the model (overrides the config)")
    parser.add_argument("--max-num-seqs", type=int,
                        help="requests verified together per pass (default: the config's, 1)")
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "echocua"),
                        help="compiler caches kept across starts (default ~/.cache/echocua)")
    parser.add_argument("--log-dir", help="append one JSON line per call to LOG_DIR/calls.jsonl")
    parser.add_argument("--sampled-verification", action="store_true",
                        help="also draft for sampling requests (temperature, top-k, top-p) and verify by sampling")
    parser.add_argument("--engine", action="append", default=[], metavar="KEY=JSON",
                        help="add or replace one vLLM engine argument of the config, e.g. gpu_memory_utilization=0.9")
    args = parser.parse_args(argv)
    if args.port is None and args.uds is None:
        args.port = 8000
    if args.max_num_seqs is not None and args.max_num_seqs < 1:
        parser.error("--max-num-seqs must be at least 1")
    return args


def apply_overrides(config, args):
    if args.model:
        config["model"] = args.model
    if args.max_num_seqs is not None:
        config["engine"]["max_num_seqs"] = args.max_num_seqs
    for item in args.engine:
        key, _, value = item.partition("=")
        if not key or not value:
            raise ValueError(f"--engine expects KEY=JSON, got {item!r}")
        config["engine"][key] = json.loads(value)
    return config


def main(argv=None):
    args = parse_args(argv)
    from echotree.vllm.engine import load_server_config, runtime_environment   # YAML only: no torch yet
    config = apply_overrides(load_server_config(args.config), args)
    scratch = Path(tempfile.mkdtemp(prefix="echotree-"))
    environment = runtime_environment(config, scratch, args.cache_dir)
    if args.gpu is not None:
        environment.update(CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if args.sampled_verification:
        environment["ECHOTREE_SAMPLED_VERIFICATION"] = "1"      # read by echotree.drafter.request
    os.environ.update(environment)
    os.environ.setdefault("VLLM_PLUGINS", "")       # no third-party vLLM plugin is loaded implicitly
    tempfile.tempdir = str(scratch / "tmp")
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    engine, servers = None, []
    try:
        from echotree.server import app as http_app
        from echotree.server.engine import EchoTreeEngine
        engine = EchoTreeEngine(config, rendezvous_path=scratch / "dist" / "file-store")
        app = http_app.App(engine, model_name=config["served_model_name"], api_key=args.api_key, log_dir=args.log_dir)
        servers, where = http_app.start(app, host=args.host, port=args.port, uds=args.uds)
        print(f"EchoTree server ready: {where} model={config['served_model_name']} "
              f"max_num_seqs={engine.max_num_seqs}", file=sys.stderr, flush=True)
        engine.serve(stop)
    finally:
        from echotree.server import app as http_app
        http_app.stop(servers, args.uds)
        if engine is not None:
            engine.close()
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
