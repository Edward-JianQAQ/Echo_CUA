"""Tree verification inside vLLM 0.19's ``GPUModelRunner``.

``EchoTreeModelRunner`` overrides four runner methods and calls the stock method in each of them;
``adopt(runner)`` turns the stock runner built by ``Worker.init_device`` into it.

Per verification pass of one request:

1. ``_prepare_inputs``: after vLLM built the inputs, take the tree the drafter offered for this request at the
   previous step. If vLLM scheduled exactly its first n tokens (n >= 2), add ``depth[i] - i`` to the positions
   (rotary positions by depth; the slot mapping already used sequential positions) and stage the parent array
   for the attention builder and the walk buffers. Otherwise the pass runs as a plain chain through vLLM's
   sampler. M-RoPE models (Qwen2.5-VL) read ``mrope_positions`` instead: a tree pass has three equal rows of
   consecutive decode positions (checked), and each row gets the same ``depth[i] - i``.
2. ``_sample``: for a staged tree, the greedy walk (or, for an opted-in T > 0 request, the sampled walk of
   ``sampling.py``: one draw per node) replaces vLLM's rejection sampler; then the accepted nodes' keys and
   values are compacted into the slots right after the context in every decoder layer. vLLM's scheduler then
   rejects the remaining draft tokens as usual.

Several requests per pass (an engine with ``max_num_seqs > 1``; ``echotree.vllm.batch``): a step whose requests
all decode with the same query count N stages every offered tree in its request's row and walks all rows on the
GPU (chains as one-path trees), then compacts each request's keys and values. Any other step stages nothing, and
vLLM's sampler verifies the scheduled tokens as chains. A step with a single request takes the path above, so an
opted-in T > 0 request uses the sampled walk there; a multi-request step stages trees only when every row
decodes greedily.
"""
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from . import batch as batch_ops
from . import tree as tree_ops
from .attention import TREE_STAGE, decoder_impls
from .kernels import WalkBuffers, compact_kv
from .sampling import node_targets, request_sampling


class TreeVerifier:
    """Per-runner state: offered trees, the staged tree(s) of the current step, pass counts."""

    def __init__(self, runner):
        self.runner = runner
        self.stage = TREE_STAGE
        self.walk = WalkBuffers(runner.device)
        self.pending = {}          # request id -> (step id, TreeSpec) offered for that step
        self.current = None        # (request id, step id, TreeSpec) staged in this step
        self.mode = None           # its tree_ops.sampling_mode: "greedy" or "sampled"
        self.next_step_id = 0
        self.passes = {}           # request id -> pass counts (see count_pass)
        self._layers = None
        # several requests per pass (echotree.vllm.batch); False for a max_num_seqs = 1 engine
        self.batch = batch_ops.batch_mode(getattr(runner, "vllm_config", None))
        self.current_batch = None  # (step id, [(request id, TreeSpec)] in batch order) staged in this step
        self.batch_walk = None
        self.batch_steps = dict(steps=0, multi=0, eligible=0, staged=0, rows_staged=0, rows_walked=0,
                                dropped_offers=0, non_greedy_steps=0)

    # ---- drafter side ----------------------------------------------------------------------
    def offer(self, request_id, spec):
        """The drafter's tree for the request's next pass (one per request and step)."""
        if request_id in self.pending:
            raise RuntimeError("unconsumed tree offer already exists")
        self.pending[request_id] = (self.next_step_id, spec)

    def clear_request(self, request_id):
        if self.current is not None and self.current[0] == request_id:
            raise RuntimeError("cannot clear a tree while its forward is pending")
        if self.current_batch is not None and any(rid == request_id for rid, _ in self.current_batch[1]):
            raise RuntimeError("cannot clear a tree while its forward is pending")
        self.pending.pop(request_id, None)

    def take_passes(self, request_id):
        return self.passes.pop(request_id, {})

    # ---- runner hooks ----------------------------------------------------------------------
    def after_prepare(self, scheduler_output, num_scheduled_tokens, spec_decode_metadata):
        import torch
        runner = self.runner
        step = self.next_step_id
        self.next_step_id += 1
        self.stage.begin_step(step)
        self.current = None
        self.current_batch = None
        request_ids = runner.input_batch.req_ids
        if self.batch:
            self.batch_steps["steps"] += 1
            # an offer of a request this step does not schedule (preempted, or left out by the scheduler) would
            # turn stale: drop it now
            for rid in [r for r in self.pending if r not in set(request_ids)]:
                del self.pending[rid]
                self.batch_steps["dropped_offers"] += 1
        if len(request_ids) != 1:
            if self.batch:
                return self._after_prepare_batch(scheduler_output, num_scheduled_tokens, spec_decode_metadata, step,
                                                 list(request_ids))
            if any(r in self.pending for r in request_ids):
                raise RuntimeError("tree verification of several requests needs an engine with max_num_seqs > 1")
            return
        rid = request_ids[0]
        offered = self.pending.pop(rid, None)
        staged = None
        if offered is not None:
            offered_step, offered_spec = offered
            if offered_step != step:
                raise RuntimeError("stale offered TreeSpec")
            if runner.use_async_scheduling or runner.uses_xdrope_dim:
                raise RuntimeError("tree runner needs synchronous scheduling and a 1D-RoPE or M-RoPE decoder")
            n = int(num_scheduled_tokens[0])
            scheduled = scheduler_output.scheduled_spec_decode_tokens.get(rid, ())
            staged = tree_ops.scheduled_prefix(offered_spec, runner.input_ids.cpu[:n].tolist(), scheduled)
        self.count_pass(rid, scheduler_output, staged is not None,
                        self._prefill_rows(scheduler_output, num_scheduled_tokens, [rid])[0])
        if staged is None:
            return
        if spec_decode_metadata is None:
            raise RuntimeError("staged tree lacks speculative logits metadata")
        if len(runner.kv_cache_config.kv_cache_groups) != 1:
            raise RuntimeError("tree runner supports one decoder KV group")
        params = runner.requests[rid].sampling_params
        mode = tree_ops.sampling_mode(runner.input_batch.sampling_metadata, params)
        if mode is None:
            raise RuntimeError("tree runner supports only unprocessed greedy/no-logprobs/no-penalty sampling "
                               "(or, opted in, plain temperature/top-k/top-p sampling)")
        n = len(staged.tok)
        delta = torch.tensor(tree_ops.position_offsets(staged.depth), dtype=torch.int64, device=runner.device)
        if runner.uses_mrope:   # Qwen2.5-VL: the model reads mrope_positions.gpu, not positions
            tree_ops.check_mrope_decode_rows(runner.mrope_positions.np[:, :n])
        runner.positions[:n].add_(delta)  # compute_slot_mapping already used sequential positions.
        if runner.uses_mrope:   # _prepare_inputs already copied .cpu -> .gpu on this stream: offset all 3 rows
            runner.mrope_positions.gpu[:, :n].add_(delta)
        self.stage.stage(0, staged.parent, step_id=step, n_valid=staged.n_valid)
        self.walk.stage(staged)
        self.current = (rid, step, staged)
        self.mode = mode

    def sample(self, logits, spec_decode_metadata, stock_sample):
        if self.current_batch is not None:
            return self._sample_batch(logits, spec_decode_metadata)
        if self.current is None:
            return stock_sample(logits, spec_decode_metadata)
        runner = self.runner
        rid, step, spec = self.current
        if step != self.stage.step_id or not self.stage.consumed:
            raise RuntimeError("stale/unconsumed tree attention state")
        if spec_decode_metadata is None or logits.shape[0] != len(spec.tok):
            raise RuntimeError("tree logits do not match staged query rows")
        metadata = runner.input_batch.sampling_metadata
        if tree_ops.sampling_mode(metadata, runner.requests[rid].sampling_params) != self.mode:
            raise RuntimeError("unsupported sampling metadata changed after tree forward")
        if self.mode == "greedy":
            output = self.walk.sample(logits)
        else:
            output = self.walk.walk(node_targets(logits, **request_sampling(metadata)))
        # execute_model_state was cleared before _sample: use the persistent slot mapping.
        slots = runner.input_batch.block_table[0].slot_mapping.gpu
        for layer in self._decoder_layers():
            compact_kv(layer.kv_cache, slots, self.walk.path, self.walk.accepted)
        self.current = None
        from vllm.v1.outputs import SamplerOutput
        return SamplerOutput(sampled_token_ids=output, logprobs_tensors=None)

    def _decoder_layers(self):
        if self._layers is None:
            from .attention import EchoTreeAttentionImpl
            layers = decoder_impls(self.runner.vllm_config)
            if not layers or any(not isinstance(x.impl, EchoTreeAttentionImpl) or not x.impl._split_ok for x in layers):
                raise RuntimeError("tree layer cannot use supported split attention")
            self._layers = layers
        return self._layers

    def count_pass(self, rid, scheduler_output, tree, prefill):
        """Pass counts of one request: prefill (see ``_prefill_rows``), tree, chain or plain."""
        counts = self.passes.setdefault(rid, dict(prefill=0, tree=0, chain=0, plain=0))
        if prefill:
            counts["prefill"] += 1
        elif tree:
            counts["tree"] += 1
        elif scheduler_output.scheduled_spec_decode_tokens.get(rid):
            counts["chain"] += 1
        else:
            counts["plain"] += 1

    # ---- several requests per pass (echotree.vllm.batch; never reached with max_num_seqs = 1) --------------
    def _after_prepare_batch(self, scheduler_output, num_scheduled_tokens, spec_decode_metadata, step, request_ids):
        """Stage the offered trees of a uniform all-decode step (one row per request); otherwise stage nothing."""
        import torch
        runner = self.runner
        batch = runner.input_batch
        B = len(request_ids)
        self.batch_steps["multi"] += 1
        offers = {}
        for rid in request_ids:
            offered = self.pending.pop(rid, None)
            if offered is not None:
                if offered[0] != step:
                    raise RuntimeError("stale offered TreeSpec")
                offers[rid] = offered[1]
        counts = [int(num_scheduled_tokens[i]) for i in range(B)]
        N = counts[0]
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        # eligible: every request decodes with N scheduled tokens, N - 1 of them drafts (a resumed request can
        # bring N recompute tokens and no drafts)
        eligible = (spec_decode_metadata is not None and all(c == N for c in counts) and 2 <= N <= tree_ops.WALK_ROWS
                    and all(int(batch.num_computed_tokens_cpu[i]) >= int(batch.num_prompt_tokens[i]) for i in range(B))
                    and all(len(spec_tokens.get(rid, ())) == N - 1 for rid in request_ids))
        staged, tokens = {}, None
        if eligible:
            self.batch_steps["eligible"] += 1
            if offers:
                if runner.use_async_scheduling or runner.uses_xdrope_dim:
                    raise RuntimeError("tree runner needs synchronous scheduling and a 1D-RoPE or M-RoPE decoder")
                metadata = runner.input_batch.sampling_metadata
                if any(tree_ops.sampling_mode(metadata, runner.requests[rid].sampling_params) != "greedy"
                       for rid in request_ids):        # the walk replaces every row's sampler: stage nothing
                    self.batch_steps["non_greedy_steps"] += 1
                else:
                    tokens = runner.input_ids.cpu[:B * N].tolist()
                    for i, rid in enumerate(request_ids):
                        if rid in offers:
                            spec = tree_ops.scheduled_prefix(offers[rid], tokens[i * N:(i + 1) * N], spec_tokens.get(rid, ()))
                            if spec is not None and len(spec.tok) == N:
                                staged[i] = spec
        prefill = self._prefill_rows(scheduler_output, num_scheduled_tokens, request_ids)
        for i, rid in enumerate(request_ids):
            self.count_pass(rid, scheduler_output, i in staged, prefill[i])
        if not staged:
            return
        if len(runner.kv_cache_config.kv_cache_groups) != 1:
            raise RuntimeError("tree runner supports one decoder KV group")
        rows = []
        for i, rid in enumerate(request_ids):
            spec = staged.get(i)
            if spec is None:                 # chain row: walked as a one-path tree (vLLM's greedy rejection)
                spec = batch_ops.chain_spec(tokens[i * N:(i + 1) * N])
            else:
                delta = torch.tensor(tree_ops.position_offsets(spec.depth), dtype=torch.int64, device=runner.device)
                if runner.uses_mrope:        # the model reads mrope_positions.gpu: this request's rows
                    tree_ops.check_mrope_decode_rows(runner.mrope_positions.np[:, i * N:(i + 1) * N])
                runner.positions[i * N:(i + 1) * N].add_(delta)
                if runner.uses_mrope:
                    runner.mrope_positions.gpu[:, i * N:(i + 1) * N].add_(delta)
                self.stage.stage(i, spec.parent, step_id=step, n_valid=spec.n_valid)
            rows.append((rid, spec))
        if self.batch_walk is None:
            capacity = int(runner.vllm_config.scheduler_config.max_num_seqs)
            self.batch_walk = batch_ops.BatchWalkBuffers(runner.device, capacity)
        self.batch_walk.stage([spec for _, spec in rows])
        self.current_batch = (step, rows)
        self.batch_steps["staged"] += 1
        self.batch_steps["rows_staged"] += len(staged)
        self.batch_steps["rows_walked"] += B

    def _sample_batch(self, logits, spec_decode_metadata):
        runner = self.runner
        step, rows = self.current_batch
        if step != self.stage.step_id or not self.stage.consumed:
            raise RuntimeError("stale/unconsumed tree attention state")
        B, N = len(rows), len(rows[0][1].tok)
        if spec_decode_metadata is None or logits.shape[0] != B * N:
            raise RuntimeError("tree logits do not match staged query rows")
        metadata = runner.input_batch.sampling_metadata
        if any(tree_ops.sampling_mode(metadata, runner.requests[rid].sampling_params) != "greedy" for rid, _ in rows):
            raise RuntimeError("unsupported sampling metadata changed after tree forward")
        output = self.batch_walk.sample(logits)
        slots = runner.input_batch.block_table[0].slot_mapping.gpu
        walk = self.batch_walk
        for layer in self._decoder_layers():
            batch_ops.compact_kv_batch(layer.kv_cache, slots, walk.path[:B], walk.accepted[:B], queries=N)
        self.current_batch = None
        from vllm.v1.outputs import SamplerOutput
        return SamplerOutput(sampled_token_ids=output[:, :N], logprobs_tensors=None)

    def _prefill_rows(self, scheduler_output, num_scheduled_tokens, request_ids):
        """Per row: does it prefill? Yes when prompt tokens are left to compute, or when it schedules more tokens
        than one plus its drafts (a resumed request recomputes its output)."""
        batch = self.runner.input_batch
        spec = scheduler_output.scheduled_spec_decode_tokens
        prefill = []
        for i, rid in enumerate(request_ids):
            prompt = int(batch.num_computed_tokens_cpu[i]) < int(batch.num_prompt_tokens[i])
            extra = int(num_scheduled_tokens[i]) > 1 + len(spec.get(rid, ()))
            prefill.append(prompt or extra)
        return prefill


class EchoTreeModelRunner(GPUModelRunner):
    """GPUModelRunner with EchoTree's tree verification and drafter lifecycle hooks."""

    tree_verifier: TreeVerifier

    def _update_states(self, scheduler_output):
        # Finished requests leave the drafter before vLLM drops their state; new requests
        # join after vLLM created it.
        self.drafter.on_finished(scheduler_output.finished_req_ids)
        result = super()._update_states(scheduler_output)
        self.drafter.on_scheduled(scheduler_output.scheduled_new_reqs)
        return result

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        result = super()._prepare_inputs(scheduler_output, num_scheduled_tokens)
        self.tree_verifier.after_prepare(scheduler_output, num_scheduled_tokens, result[1])
        return result

    def _sample(self, logits, spec_decode_metadata):
        return self.tree_verifier.sample(logits, spec_decode_metadata, super()._sample)

    def _determine_batch_execution_and_padding(self, num_tokens, num_reqs, num_scheduled_tokens_np,
                                               max_num_scheduled_tokens, use_cascade_attn,
                                               allow_microbatching=True, force_eager=False,
                                               force_uniform_decode=None, **kwargs):
        batch = self.input_batch
        real_step = force_uniform_decode is None       # graph capture and dummy runs pass an explicit value
        force_uniform_decode = tree_ops.force_uniform_decode(
            force_uniform_decode, batch.num_computed_tokens_cpu[:num_reqs], batch.num_prompt_tokens[:num_reqs])
        result = super()._determine_batch_execution_and_padding(
            num_tokens=num_tokens, num_reqs=num_reqs, num_scheduled_tokens_np=num_scheduled_tokens_np,
            max_num_scheduled_tokens=max_num_scheduled_tokens, use_cascade_attn=use_cascade_attn,
            allow_microbatching=allow_microbatching, force_eager=force_eager,
            force_uniform_decode=force_uniform_decode, **kwargs)
        verifier = getattr(self, "tree_verifier", None)
        if real_step and verifier is not None and verifier.batch:
            check_dispatch(result[0], result[1], num_reqs)
        return result


def check_dispatch(cudagraph_mode, batch_desc, num_reqs):
    """With several requests per pass, a FULL uniform decode graph must not be padded with extra requests: padded
    rows would reach the attention builder with stale state."""
    full = getattr(cudagraph_mode, "name", str(cudagraph_mode)) == "FULL"
    padded = getattr(batch_desc, "num_reqs", None)
    if full and getattr(batch_desc, "uniform", False) and padded is not None and int(padded) != int(num_reqs):
        raise RuntimeError(f"FULL uniform decode padded from {num_reqs} to {padded} requests; every 16*b "
                           "(b <= max_num_seqs) must be a CUDA-graph capture size")


def check_capture_sizes(vllm_config):
    """Before graph capture, with several requests per pass: every uniform decode of b <= max_num_seqs requests
    x 16 queries has its own capture size, so FULL uniform decodes are never padded."""
    seqs = int(vllm_config.scheduler_config.max_num_seqs)
    sizes = set(vllm_config.compilation_config.cudagraph_capture_sizes or ())
    missing = [16 * b for b in range(1, seqs + 1) if 16 * b not in sizes]
    if missing:
        raise RuntimeError(f"max_num_seqs={seqs} needs CUDA-graph capture sizes {missing}; have {sorted(sizes)}")


def adopt(runner):
    """Turn the stock runner into an EchoTreeModelRunner (call once, right after construction)."""
    if type(runner) is not GPUModelRunner:
        raise RuntimeError(f"stock vLLM V1 GPUModelRunner required, got {type(runner).__name__}")
    if runner.use_async_scheduling:
        raise RuntimeError("EchoTree verification requires synchronous scheduling")
    runner.__class__ = EchoTreeModelRunner
    runner.tree_verifier = TreeVerifier(runner)
    return runner
