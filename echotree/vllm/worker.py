"""``EchoTreeWorker``: the vLLM 0.19 GPU worker of EchoTree (``worker_cls`` of the engine).

Importing this module registers the EchoTree attention backend for FLASH_ATTN (vLLM imports the worker class
before it builds the model).

init_device:  check the engine settings EchoTree depends on, install the proposer, build the stock runner,
              adopt it as ``EchoTreeModelRunner`` and bind the drafter.
load_model:   load the target, check the decoder attention layers, put the GRU drafter on the GPU.
compile_or_warm_up_model:  with several requests per pass, every 16*b (b <= max_num_seqs) must be a CUDA-graph
              capture size (``runner.check_capture_sizes``).

RPCs (``LLM.llm_engine.model_executor.collective_rpc``), used by ``echotree.server``:

  echotree_begin(identity)             request identity before scheduling
  echotree_flush(returned)             commit a finished response to its episode's history
  echotree_abort(request_id, keep)     close a failed or cancelled request without a commit; ``keep``: its
                                       output so far becomes the episode's recycled draft
  echotree_hold(returned)              a finished speculative trial waits for commit or discard
  echotree_commit(request_id) / echotree_discard(request_id, keep)
                                       the held response joins the history / is dropped (and recycled)
  echotree_forget(episode)             drop one episode's history
  echotree_reset()                     drop every episode's history
  echotree_state()                     open calls, episodes, completed calls
  echotree_effective()                 effective engine settings, for the server's start-up check
  echotree_student_graph_check()       the batched GRU drafter's CUDA graphs against their eager paths
"""
import os

from vllm.v1.worker.gpu_worker import Worker

from . import attention, proposer, runner

attention.register()


class EchoTreeWorker(Worker):
    def init_device(self):
        import vllm
        vc = self.vllm_config
        spec = vc.speculative_config
        if vllm.__version__ != "0.19.0":
            raise RuntimeError("EchoTree requires vLLM 0.19.0")
        if spec is None or spec.method != "ngram" or spec.num_speculative_tokens != proposer.NUM_DRAFT_TOKENS:
            raise RuntimeError("EchoTree requires speculative_config method=ngram, num_speculative_tokens=15")
        if vc.model_config.max_model_len != proposer.MAX_MODEL_LEN:
            raise RuntimeError("EchoTree pins max_model_len (and FA2 max_seqlen_k) to 32768")
        if self.use_v2_model_runner or vc.scheduler_config.async_scheduling:
            raise RuntimeError("EchoTree requires the V1 model runner and synchronous scheduling")
        proposer.install()
        super().init_device()
        model_runner = self.model_runner
        if type(model_runner.drafter) is not proposer.EchoTreeProposer:
            raise RuntimeError("EchoTreeProposer was not installed as vLLM's ngram proposer")
        runner.adopt(model_runner)
        model_runner.drafter.bind_runner(model_runner)

    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        attention.assert_installed(self.vllm_config)
        self.model_runner.drafter.attach_student("cuda")

    def compile_or_warm_up_model(self):
        if self.model_runner.tree_verifier.batch:          # no padded FULL uniform decodes
            runner.check_capture_sizes(self.vllm_config)
        return super().compile_or_warm_up_model()

    # ---- RPCs ----------------------------------------------------------------------------
    def echotree_begin(self, identity):
        self.model_runner.drafter.begin(identity)

    def echotree_flush(self, returned):
        return self.model_runner.drafter.flush(returned)

    def echotree_abort(self, request_id=None, keep=False):
        return self.model_runner.drafter.abort(request_id, keep)

    def echotree_hold(self, returned):
        return self.model_runner.drafter.hold(returned)

    def echotree_commit(self, request_id):
        return self.model_runner.drafter.commit(request_id)

    def echotree_discard(self, request_id, keep=True):
        return self.model_runner.drafter.discard(request_id, keep)

    def echotree_reset(self):
        self.model_runner.drafter.reset()

    def echotree_forget(self, episode):
        self.model_runner.drafter.forget(episode)

    def echotree_state(self):
        return self.model_runner.drafter.state()

    def echotree_student_graph_check(self):
        """The GRU drafter's captured CUDA graphs against their eager paths: {batch size: rows that differ}, all
        zeros when right; None without a GRU or graphs."""
        student = self.model_runner.drafter.drafter.student
        check = getattr(student, "graph_self_check", None)
        return None if check is None else check()

    def echotree_effective(self):
        vc = self.vllm_config
        impls = [layer.impl for layer in attention.decoder_impls(vc)]
        return dict(
            vllm="0.19.0", model=vc.model_config.model, dtype=str(vc.model_config.dtype),
            max_model_len=vc.model_config.max_model_len, max_num_seqs=vc.scheduler_config.max_num_seqs,
            max_num_batched_tokens=vc.scheduler_config.max_num_batched_tokens,
            async_scheduling=bool(vc.scheduler_config.async_scheduling),
            graph_mode=str(vc.compilation_config.cudagraph_mode),
            capture_sizes=list(vc.compilation_config.cudagraph_capture_sizes or []),
            prefix_cache=bool(vc.cache_config.enable_prefix_caching),
            num_gpu_blocks=vc.cache_config.num_gpu_blocks, block_size=vc.cache_config.block_size,
            kv_cache_memory_bytes=vc.cache_config.kv_cache_memory_bytes,
            mm_processor_cache_gb=vc.model_config.multimodal_config.mm_processor_cache_gb,
            worker_cls=str(vc.parallel_config.worker_cls), runner_cls=type(self.model_runner).__name__,
            distributed_executor_backend=vc.parallel_config.distributed_executor_backend,
            visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
            speculative_config=dict(method=vc.speculative_config.method,
                                    num_speculative_tokens=vc.speculative_config.num_speculative_tokens),
            decoder_attention=[dict(cls=type(i).__name__, fa_version=getattr(i, "vllm_flash_attn_version", None),
                                    split_ok=getattr(i, "_split_ok", None)) for i in impls],
            drafter=dict(config=os.environ.get("ECHOTREE_DRAFTER_CONFIG"),
                         prior_sha256=self.model_runner.drafter.config.prior.sha256,
                         **self.model_runner.drafter.state()))
