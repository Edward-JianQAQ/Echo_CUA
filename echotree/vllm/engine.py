"""How the vLLM engine is built for EchoTree: server configuration, engine arguments, process environment.

A server configuration is one YAML file (see ``configs/``)::

    version: 1
    model: xlangai/OpenCUA-7B            # Hugging Face id or local path
    served_model_name: opencua-7b
    drafter_config: drafter-opencua-7b.yaml   # relative to this file
    engine: {...}                         # keyword arguments of ``vllm.LLM``
    environment: {...}                    # process environment, applied before torch / vLLM are imported
    warmup: {calls: 2, max_tokens: 128}

``engine_kwargs`` turns it into the arguments of ``vllm.LLM`` with EchoTree's worker class.
``runtime_environment`` gives the environment of the engine process: the configuration's variables, the
drafter configuration for the worker, compiler caches and a private temporary directory. It must be applied
before torch, numpy or vLLM are imported.
"""
import copy
import os
from pathlib import Path

import yaml

WORKER_CLS = "echotree.vllm.worker.EchoTreeWorker"
DRAFTER_CONFIG_ENV = "ECHOTREE_DRAFTER_CONFIG"
# compiler caches: kept in the cache directory across starts, so a restart reuses the compiled kernels
COMPILER_CACHES = {"VLLM_CACHE_ROOT": "vllm", "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
                   "HF_MODULES_CACHE": "hfmodules", "CUDA_CACHE_PATH": "cuda",
                   "NUMBA_CACHE_DIR": "numba"}


def load_server_config(path):
    """Read a server YAML; ``drafter_config`` is resolved relative to the file."""
    path = Path(path).resolve()
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, dict) or doc.get("version") != 1:
        raise ValueError(f"{path}: unsupported server config version")
    for key in ("model", "served_model_name", "drafter_config", "engine"):
        if key not in doc:
            raise ValueError(f"{path}: missing key {key!r}")
    drafter = Path(doc["drafter_config"])
    doc["drafter_config"] = str(drafter if drafter.is_absolute() else (path.parent / drafter).resolve())
    doc.setdefault("environment", {})
    doc.setdefault("warmup", {})
    doc["_path"] = str(path)
    return doc


def drafter_config_path():
    """The drafter YAML the worker loads (set by ``runtime_environment``)."""
    path = os.environ.get(DRAFTER_CONFIG_ENV)
    if not path:
        raise RuntimeError(f"{DRAFTER_CONFIG_ENV} is not set: start the engine through echotree.server, "
                           "or apply echotree.vllm.engine.runtime_environment first")
    return path


def engine_kwargs(config):
    """``vllm.LLM(**kwargs)`` of the EchoTree engine (a fresh dict; vLLM mutates nested dicts)."""
    kwargs = dict(model=config["model"])
    kwargs.update(copy.deepcopy(config["engine"]))
    kwargs["worker_cls"] = WORKER_CLS
    return kwargs


def runtime_environment(config, scratch, cache_dir=None):
    """Environment variables of the engine process.

    ``scratch``: a fresh private directory of this start (temporary files and the torch.distributed file store
    at ``scratch/dist/file-store``). ``cache_dir``: where the compiler caches live; kept across starts when
    given, otherwise inside ``scratch``.
    """
    scratch = Path(scratch)
    for name in ("tmp", "dist"):
        (scratch / name).mkdir(parents=True, exist_ok=True)
    caches = Path(cache_dir) if cache_dir is not None else scratch / "cache"
    env = {k: str(v) for k, v in (config.get("environment") or {}).items()}
    for variable, name in COMPILER_CACHES.items():
        (caches / name).mkdir(parents=True, exist_ok=True)
        env[variable] = str(caches / name)
    env["TMPDIR"] = str(scratch / "tmp")
    env[DRAFTER_CONFIG_ENV] = config["drafter_config"]
    return env


def patch_file_rendezvous(path):
    """Let the single-process executor's torch.distributed rendezvous use a file store instead of a TCP port,
    so the engine itself opens no network port."""
    from vllm.v1.executor import uniproc_executor
    path = Path(path).resolve()

    def distributed_args(self):
        return "file://" + str(path), 0, 0
    uniproc_executor.UniProcExecutor._distributed_args = distributed_args
