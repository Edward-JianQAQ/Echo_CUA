"""How EchoTree enters a vLLM engine, on the CPU.

* a server configuration gives the arguments of ``vllm.LLM`` and the environment of the engine process;
* the worker class resolves as vLLM resolves ``worker_cls``; with it, FLASH_ATTN is EchoTree's attention backend,
  and EchoTree's proposer takes the place of vLLM's n-gram proposer;
* the worker checks the engine settings that EchoTree depends on, adopts the runner that vLLM built and binds the
  drafter to it;
* the adopted runner calls vLLM's own methods around the drafter and verifier hooks, in a fixed order.

vLLM's device set-up and model loading are replaced by stand-ins: no model is loaded.
"""
import inspect
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402
from vllm.v1.worker.gpu_model_runner import GPUModelRunner  # noqa: E402
from vllm.v1.worker.gpu_worker import Worker  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import load_config  # noqa: E402
from echotree.vllm import engine  # noqa: E402

SERVER_CONFIGS = (ROOT / "configs" / "server-opencua-7b.yaml", ROOT / "configs" / "server-gui-owl-7b.yaml")


# ---- the server configuration ---------------------------------------------------------------------------------------
def test_server_config_gives_engine_arguments_and_environment():
    for path in SERVER_CONFIGS:
        config = engine.load_server_config(path)
        drafter = load_config(config["drafter_config"])             # named relative to the server configuration
        assert Path(config["drafter_config"]).is_absolute() and config["_path"] == str(path.resolve())
        arguments = engine.engine_kwargs(config)
        assert arguments["model"] == config["model"] and arguments["worker_cls"] == engine.WORKER_CLS
        # what the worker and the drafter require of the engine
        assert arguments["speculative_config"]["method"] == "ngram"
        assert arguments["speculative_config"]["num_speculative_tokens"] == drafter.num_draft_tokens == 15
        assert arguments["max_model_len"] == drafter.max_model_len == 32768
        assert arguments["async_scheduling"] is False and arguments["attention_backend"] == "FLASH_ATTN"
        arguments["speculative_config"]["method"] = "changed"       # vLLM may change its arguments: a copy each time
        assert engine.engine_kwargs(config)["speculative_config"]["method"] == "ngram"
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            environment = engine.runtime_environment(config, scratch / "run")
            assert environment[engine.DRAFTER_CONFIG_ENV] == config["drafter_config"]
            assert environment["TMPDIR"] == str(scratch / "run" / "tmp") and (scratch / "run" / "dist").is_dir()
            for variable, name in engine.COMPILER_CACHES.items():
                assert environment[variable] == str(scratch / "run" / "cache" / name)
                assert Path(environment[variable]).is_dir()
            assert all(isinstance(value, str) for value in environment.values())
            assert {name: environment[name] for name in config["environment"]} == {
                name: str(value) for name, value in config["environment"].items()}
            kept = engine.runtime_environment(config, scratch / "run", cache_dir=scratch / "kept")
            assert kept["NUMBA_CACHE_DIR"] == str(scratch / "kept" / "numba") and (scratch / "kept" / "triton").is_dir()


def test_server_config_is_checked():
    doc = yaml.safe_load(SERVER_CONFIGS[0].read_text())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "server.yaml"

        def load(**changes):
            path.write_text(yaml.safe_dump({name: value for name, value in {**doc, **changes}.items()
                                            if value is not None}))
            return engine.load_server_config(path)
        config = load(drafter_config="drafters/model.yaml", environment=None, warmup=None)
        assert config["drafter_config"] == str(Path(folder).resolve() / "drafters" / "model.yaml")
        assert config["environment"] == {} and config["warmup"] == {}
        assert engine.runtime_environment(config, Path(folder) / "run")["TMPDIR"].endswith("tmp")
        fakes.raises(ValueError, load, version=2)
        for name in ("model", "served_model_name", "drafter_config", "engine"):
            assert name in str(fakes.raises(ValueError, load, **{name: None}))
        path.write_text("- not a mapping")
        fakes.raises(ValueError, engine.load_server_config, path)


def test_worker_finds_the_drafter_config_in_the_environment():
    with fakes.environment(**{engine.DRAFTER_CONFIG_ENV: None}):
        assert engine.DRAFTER_CONFIG_ENV in str(fakes.raises(RuntimeError, engine.drafter_config_path))
    with fakes.environment(**{engine.DRAFTER_CONFIG_ENV: "some/drafter.yaml"}):
        assert engine.drafter_config_path() == "some/drafter.yaml"


def test_rendezvous_uses_a_file_instead_of_a_port():
    from vllm.v1.executor.uniproc_executor import UniProcExecutor
    missing = object()
    saved = UniProcExecutor.__dict__.get("_distributed_args", missing)
    try:
        with tempfile.TemporaryDirectory() as folder:
            engine.patch_file_rendezvous(Path(folder) / "file-store")
            store = "file://" + str(Path(folder).resolve() / "file-store")
            assert UniProcExecutor._distributed_args(None) == (store, 0, 0)
    finally:
        if saved is missing:
            del UniProcExecutor._distributed_args
        else:
            UniProcExecutor._distributed_args = saved


# ---- registration ---------------------------------------------------------------------------------------------------
def propose_layout(cls):
    return [(p.name, p.kind, p.default) for p in inspect.signature(cls.propose).parameters.values()]


def test_worker_class_attention_backend_and_proposer_are_registered():
    import vllm.v1.spec_decode.ngram_proposer as ngram
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    worker = resolve_obj_by_qualname(engine.WORKER_CLS)             # importing the worker registers the backend
    from echotree.vllm import attention, proposer
    assert issubclass(worker, Worker) and worker.__name__ == "EchoTreeWorker"
    backend = AttentionBackendEnum.FLASH_ATTN.get_class()
    assert backend is attention.EchoTreeAttentionBackend and issubclass(backend, FlashAttentionBackend)
    assert backend.get_impl_cls() is attention.EchoTreeAttentionImpl
    assert backend.get_builder_cls() is attention.EchoTreeMetadataBuilder
    assert backend.get_name() == "FLASH_ATTN" and backend.accept_output_buffer
    assert not backend.forward_includes_kv_cache_update             # vLLM writes the keys and values itself
    assert backend.get_builder_cls().get_cudagraph_support(None, None) is AttentionCGSupport.UNIFORM_BATCH
    stock = ngram.NgramProposer
    try:
        assert propose_layout(stock) == propose_layout(proposer.EchoTreeProposer)      # vLLM's calling convention
        proposer.install()
        assert ngram.NgramProposer is proposer.EchoTreeProposer
        proposer.install()                                          # installing twice changes nothing
        assert ngram.NgramProposer is proposer.EchoTreeProposer
        ngram.NgramProposer = type("ChangedProposer", (), dict(propose=lambda self, sampled_token_ids: None))
        fakes.raises(RuntimeError, proposer.install)                # another interface than the one EchoTree knows
    finally:
        ngram.NgramProposer = stock


def test_every_decoder_layer_must_be_an_echotree_layer():
    from vllm.v1.attention.backend import AttentionType
    from echotree.vllm import attention
    with fakes.cpu_verification([None, None, None]):
        assert attention.assert_installed(None) == 3
    foreign = SimpleNamespace(impl=SimpleNamespace(attn_type=AttentionType.DECODER, _split_ok=True), kv_cache=None)
    for layers in ({}, fakes.decoder_layers([None], split_ok=False), {"layer": foreign}):
        with fakes.cpu_verification(None, layers=layers):
            fakes.raises(RuntimeError, attention.assert_installed, None)


# ---- the runner and the worker --------------------------------------------------------------------------------------
def test_runner_hooks_call_vllm_in_order():
    from echotree.vllm.runner import EchoTreeModelRunner, TreeVerifier, adopt
    events = []
    saved = {name: getattr(GPUModelRunner, name) for name in ("_update_states", "_prepare_inputs", "_sample")}
    GPUModelRunner._update_states = lambda self, step: events.append("vLLM updates its request states") or "states"
    GPUModelRunner._prepare_inputs = lambda self, step, counts: events.append("vLLM prepares the inputs") or (
        "indices", "draft logits")
    GPUModelRunner._sample = lambda self, logits, metadata: events.append("vLLM samples") or "sampled"
    try:
        runner = object.__new__(GPUModelRunner)
        runner.device, runner.use_async_scheduling = "cpu", False
        assert adopt(runner) is runner and type(runner) is EchoTreeModelRunner
        assert isinstance(runner.tree_verifier, TreeVerifier) and runner.tree_verifier.runner is runner
        runner.drafter = SimpleNamespace(on_finished=lambda ids: events.append(("finished", sorted(ids))),
                                         on_scheduled=lambda requests: events.append(("scheduled", list(requests))))
        runner.tree_verifier = SimpleNamespace(
            after_prepare=lambda step, counts, metadata: events.append(("after prepare", counts, metadata)),
            sample=lambda logits, metadata, stock: events.append("the verifier samples") or stock(logits, metadata))
        step = SimpleNamespace(finished_req_ids={"a"}, scheduled_new_reqs=["b"])
        assert runner._update_states(step) == "states"
        assert runner._prepare_inputs(step, [16]) == ("indices", "draft logits")
        assert runner._sample("logits", "metadata") == "sampled"
        assert events == [("finished", ["a"]), "vLLM updates its request states", ("scheduled", ["b"]),
                          "vLLM prepares the inputs", ("after prepare", [16], "draft logits"),
                          "the verifier samples", "vLLM samples"]
        fakes.raises(RuntimeError, adopt, runner)                   # only the runner that vLLM built is adopted
        other = object.__new__(GPUModelRunner)
        other.device, other.use_async_scheduling = "cpu", True
        fakes.raises(RuntimeError, adopt, other)
    finally:
        for name, method in saved.items():
            setattr(GPUModelRunner, name, method)


def test_worker_checks_the_engine_and_adopts_the_runner():
    import vllm.v1.spec_decode.ngram_proposer as ngram
    from echotree.vllm import attention, proposer, runner as runner_module
    from echotree.vllm.worker import EchoTreeWorker

    def worker(v2=False, max_num_seqs=1, **overrides):
        made = object.__new__(EchoTreeWorker)
        made.vllm_config, made.use_v2_model_runner = fakes.engine_config(max_num_seqs, **overrides), v2
        return made

    built = []

    def vllm_builds_the_runner(self):           # stands in for ``Worker.init_device``
        from vllm.v1.spec_decode.ngram_proposer import NgramProposer       # vLLM imports it where it is used
        runner = object.__new__(GPUModelRunner)
        runner.device, runner.use_async_scheduling, runner.vllm_config = "cpu", False, self.vllm_config
        runner.drafter = NgramProposer(self.vllm_config)
        self.model_runner = runner
        built.append(runner)
    saved = (Worker.init_device, Worker.load_model, Worker.compile_or_warm_up_model, attention.assert_installed,
             ngram.NgramProposer)
    Worker.init_device = vllm_builds_the_runner
    Worker.load_model = lambda self, *, load_dummy_weights=False: None
    Worker.compile_or_warm_up_model = lambda self: "warmed up"
    try:
        with fakes.environment(**{engine.DRAFTER_CONFIG_ENV: str(fakes.CONFIGS[0])}):
            for refused in (dict(num_speculative_tokens=7), dict(method="draft_model"), dict(max_model_len=4096),
                            dict(async_scheduling=True), dict(v2=True)):
                fakes.raises(RuntimeError, worker(**refused).init_device)
            assert not built                    # refused before vLLM sets up its device and runner
            made = worker()
            made.init_device()
        runner = made.model_runner
        assert built == [runner]
        assert type(runner) is runner_module.EchoTreeModelRunner and type(runner.drafter) is proposer.EchoTreeProposer
        assert isinstance(runner.tree_verifier, runner_module.TreeVerifier)
        assert runner.drafter.runner is runner and runner.drafter.eos_ids == {fakes.STOP}
        assert runner.drafter.drafter.student is None               # the GRU drafter joins when the model has loaded
        calls = []
        attention.assert_installed = lambda vllm_config: calls.append(vllm_config) or 28
        runner.drafter.attach_student = calls.append
        made.load_model()
        assert calls == [made.vllm_config, "cuda"]
        assert made.compile_or_warm_up_model() == "warmed up"
        # the worker's calls reach the proposer
        assert made.echotree_state() == dict(open_calls=0, pending_identity=False, episodes=0, completed_calls=0,
                                             gru=False, held=0, recycled_drafts=0)
        made.echotree_begin(fakes.identity("a", "episode"))
        assert made.echotree_state()["pending_identity"] is True
        assert made.echotree_abort() == 0 and made.echotree_state()["pending_identity"] is False
        fakes.raises(ValueError, made.echotree_flush, fakes.returned("a", [1]))
        fakes.raises(ValueError, made.echotree_hold, fakes.returned("a", [1]))
        fakes.raises(ValueError, made.echotree_commit, "a")
        fakes.raises(ValueError, made.echotree_discard, "a")
        made.echotree_forget("episode")
        made.echotree_reset()
        assert made.echotree_student_graph_check() is None
        # with several requests per pass, every uniform decode of up to max_num_seqs requests needs its graph size
        with fakes.environment(**{engine.DRAFTER_CONFIG_ENV: str(fakes.CONFIGS[0])}):
            several = worker(max_num_seqs=2)
            several.init_device()
        several.vllm_config.compilation_config = SimpleNamespace(cudagraph_capture_sizes=[16])
        fakes.raises(RuntimeError, several.compile_or_warm_up_model)
        several.vllm_config.compilation_config.cudagraph_capture_sizes = [1, 2, 16, 32]
        assert several.compile_or_warm_up_model() == "warmed up"
    finally:
        (Worker.init_device, Worker.load_model, Worker.compile_or_warm_up_model, attention.assert_installed,
         ngram.NgramProposer) = saved


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
