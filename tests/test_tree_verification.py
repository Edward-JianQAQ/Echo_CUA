"""Tree verification of one request per pass, on the CPU.

* the part of an offered tree that vLLM scheduled (the first rows of a tree in BFS order are a tree), and the
  position offsets that give every node the position of its depth, for 1D RoPE and for M-RoPE models;
* which requests the greedy walk may verify (plain greedy decoding), and the prefill guard;
* the greedy walk: its CPU reference and its Triton kernel emit exactly what token-by-token decoding emits;
* KV compaction: its CPU reference and its Triton kernel move the accepted nodes next to the context;
* the runner hooks: a tree pass from the offer to the sampler output, passes that vLLM's own sampler verifies,
  pass counts, and the refusals.

The Triton kernels run under Triton's interpreter; ``fakes.step_runner`` stands in for vLLM's model runner.
"""
import inspect
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["TRITON_INTERPRET"] = "1"            # run the Triton kernels on the CPU
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import make_tree_spec  # noqa: E402
from echotree.vllm import tree as ops  # noqa: E402
from echotree.vllm.attention import TREE_STAGE  # noqa: E402
from echotree.vllm.kernels import WalkBuffers, compact_kv  # noqa: E402

CACHE_SHAPE = (2, 8, 16, 2, 8)      # keys and values of one decoder layer: 8 blocks of 16 slots, 2 heads, 8 dims
SLOTS = 8 * 16
CTX = 700                           # position of the last sampled token, the root of the tree
MROPE_DELTA = -2689                 # screenshots compress M-RoPE positions: a request's delta is negative


# ---- bookkeeping ----------------------------------------------------------------------------------------------------
def test_scheduled_part_of_an_offered_tree():
    rng = random.Random(1)
    for _ in range(50):
        spec = fakes.random_tree(rng)
        assert ops.scheduled_prefix(spec, spec.tok, spec.tok[1:]) == spec
        for n in range(2, 16):                      # vLLM trimmed the drafts: the first n rows are still a tree
            part = ops.scheduled_prefix(spec, spec.tok[:n], spec.tok[1:n])
            fakes.check_tree(part, rows=n)
            assert (part.tok, part.parent, part.acc_tok) == (spec.tok[:n], spec.parent[:n], spec.acc_tok[:n])
            assert part.n_valid == min(spec.n_valid, n)
        assert ops.scheduled_prefix(spec, spec.tok[:1], ()) is None             # no draft was scheduled
        changed = list(spec.tok)
        changed[rng.randrange(16)] += 1
        assert ops.scheduled_prefix(spec, changed, changed[1:]) is None         # other tokens than the offered ones
        assert ops.scheduled_prefix(spec, spec.tok, spec.tok[1:15]) is None
        assert ops.scheduled_prefix(spec, spec.tok + (0,), spec.tok[1:] + (0,)) is None


def test_position_offsets_place_nodes_at_their_depth():
    rng = random.Random(2)
    for _ in range(50):
        spec = fakes.random_tree(rng)
        offsets = ops.position_offsets(spec.depth)
        assert [CTX + i + offsets[i] for i in range(16)] == [CTX + depth for depth in spec.depth]
    assert ops.position_offsets((0, 1, 2, 3)) == (0, 0, 0, 0)                   # a chain keeps vLLM's positions
    assert ops.position_offsets((0, 1, 1, 2, 2, 1)) == (0, 0, -1, -1, -2, -4)


def test_ancestor_masks():
    rng = random.Random(3)
    for rows in (2, 16, 16, 40, 64):
        parents = [-1] + [rng.randrange(i) for i in range(1, rows)]
        for i, word in enumerate(ops.tree_ancestors(parents)):
            ancestors, node = {i}, i
            while node:
                node = parents[node]
                ancestors.add(node)
            assert {j for j in range(64) if (word >> j) & 1} == ancestors      # the node and its ancestors
    spec = fakes.random_tree(rng)
    assert ops.tree_ancestors(spec.parent) == spec.anc
    for i, word in enumerate(ops.chain_ancestors(64)):                          # a chain: every earlier row
        assert {j for j in range(64) if (word >> j) & 1} == set(range(i + 1))
    assert ops.signed_word(1 << 63) == -(1 << 63) and ops.signed_word(5) == 5   # masks are stored as int64


def test_only_plain_greedy_requests_are_walked():
    greedy = fakes.greedy_params()
    unused = [fakes.builtin_processor("MinTokensLogitsProcessor", min_toks={}),
              fakes.builtin_processor("LogitBiasLogitsProcessor", biases={}),
              fakes.builtin_processor("ThinkingTokenBudgetLogitsProcessor", is_enabled=False)]
    assert ops.sampling_supported(fakes.sampling_metadata(), greedy)
    assert ops.sampling_supported(fakes.sampling_metadata(unused), greedy)      # vLLM installs them for every batch
    assert ops.sampling_mode(fakes.sampling_metadata(unused), greedy) == "greedy"
    used = [fakes.builtin_processor("MinTokensLogitsProcessor", min_toks={0: 3}),
            fakes.builtin_processor("LogitBiasLogitsProcessor", biases={0: 1}),
            fakes.builtin_processor("ThinkingTokenBudgetLogitsProcessor", is_enabled=True),
            fakes.builtin_processor("AnotherBuiltinProcessor"), type("CustomProcessor", (), {})()]
    for processor in used:
        assert not ops.sampling_supported(fakes.sampling_metadata(unused + [processor]), greedy)
    for change in (dict(all_greedy=False), dict(max_num_logprobs=0), dict(no_penalties=False),
                   dict(allowed_token_ids_mask="mask"), dict(bad_words_token_ids={0: [[1]]})):
        assert not ops.sampling_supported(fakes.sampling_metadata(**change), greedy), change
    for change in (dict(temperature=0.5), dict(logprobs=1), dict(prompt_logprobs=0), dict(min_tokens=2),
                   dict(stop=["x"]), dict(logit_bias={1: 1.0}), dict(structured_outputs="json")):
        request = fakes.greedy_params(**change)
        assert not ops.sampling_supported(fakes.sampling_metadata(), request), change
        assert ops.sampling_mode(fakes.sampling_metadata(), request) is None


def test_prefill_guard():
    """A step in which a request still computes its prompt is not dispatched as a uniform decode."""
    assert ops.force_uniform_decode(None, [10], [10]) is None                   # every request decodes: vLLM decides
    assert ops.force_uniform_decode(None, [3], [10]) is False
    assert ops.force_uniform_decode(None, [10, 4], [10, 5]) is False
    assert ops.force_uniform_decode(None, [10, 12], [10, 5]) is None
    for explicit in (True, False):                                              # graph capture says what it wants
        assert ops.force_uniform_decode(explicit, [3], [10]) is explicit
    # the runner hands the guarded value to vLLM together with every other argument
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from echotree.vllm.runner import EchoTreeModelRunner
    stock, seen = GPUModelRunner._determine_batch_execution_and_padding, []
    GPUModelRunner._determine_batch_execution_and_padding = lambda self, **kwargs: seen.append(kwargs) or "dispatched"
    try:
        runner = object.__new__(EchoTreeModelRunner)
        for computed, forced, passed_on in (([3], None, False), ([10], None, None), ([3], True, True)):
            runner.input_batch = SimpleNamespace(num_computed_tokens_cpu=np.array(computed),
                                                 num_prompt_tokens=np.array([10]))
            arguments = dict(num_tokens=16, num_reqs=1, num_scheduled_tokens_np=None, max_num_scheduled_tokens=16,
                             use_cascade_attn=False)
            if forced is not None:
                arguments["force_uniform_decode"] = forced
            assert runner._determine_batch_execution_and_padding(**arguments) == "dispatched"
            assert seen[-1]["force_uniform_decode"] is passed_on
            assert seen[-1]["num_tokens"] == 16 and seen[-1]["num_reqs"] == 1 and seen[-1]["allow_microbatching"]
    finally:
        GPUModelRunner._determine_batch_execution_and_padding = stock
    own = list(inspect.signature(EchoTreeModelRunner._determine_batch_execution_and_padding).parameters)
    assert own[:9] == list(inspect.signature(stock).parameters)[:9] and own[-1] == "kwargs"


# ---- the greedy walk ------------------------------------------------------------------------------------------------
def test_walk_reference_equals_sequential_decoding():
    rng = random.Random(4)
    for _ in range(300):
        spec = fakes.random_tree(rng, rows=rng.choice((2, 7, 16, 16)))
        top1 = fakes.model_top1(spec, rng)
        emitted, path = ops.walk_reference(top1, spec.parent, spec.acc_tok, spec.n_valid)
        assert emitted == fakes.sequential_decode(spec, top1) and (emitted, path) == spec.walk(top1)
        assert tuple(spec.tok[node] for node in path[1:]) == emitted[:-1]       # accepted drafts, then one more token
    spec = fakes.random_tree(rng)
    fakes.raises(ValueError, ops.walk_reference, [1] * 15, spec.parent, spec.acc_tok, spec.n_valid)
    fakes.raises(ValueError, ops.walk_reference, [-1] * 16, spec.parent, spec.acc_tok, spec.n_valid)
    fakes.raises(ValueError, ops.walk_reference, [1] * 16, spec.parent, spec.acc_tok, 17)


def test_walk_kernel_equals_sequential_decoding():
    rng = random.Random(5)
    walk = WalkBuffers(torch.device("cpu"))
    lengths = set()
    for _ in range(60):
        spec = fakes.random_tree(rng, rows=rng.choice((2, 7, 16, 16)))
        top1 = fakes.model_top1(spec, rng)
        walk.stage(spec)
        output = walk.sample(fakes.logits_for(top1))
        emitted, path = ops.walk_reference(top1, spec.parent, spec.acc_tok, spec.n_valid)
        assert emitted == fakes.sequential_decode(spec, top1)
        assert output.shape == (1, 16) and output.dtype == torch.int32
        assert output[0].tolist() == list(emitted) + [-1] * (16 - len(emitted))
        assert walk.path.tolist() == list(path) + [-1] * (16 - len(path))
        assert walk.accepted.tolist() == [len(path) - 1]
        lengths.add(len(emitted))
    assert len(lengths) > 6, lengths
    targets = torch.tensor(top1, dtype=torch.int32)
    for bad in (targets.to(torch.int64), targets[:0], targets.repeat(2).view(2, -1)):
        fakes.raises(ValueError, walk.walk, bad)
    fakes.raises(ValueError, walk.stage, make_tree_spec(7, [1], [0], [1], pad_to=17))


# ---- KV compaction --------------------------------------------------------------------------------------------------
def random_path(rng, rows=16):
    """An accepted node path as the walk gives it: the root, then rows in increasing order."""
    return [0] + sorted(rng.sample(range(1, rows), rng.randint(0, rows - 1)))


def path_tensors(slots, path):
    """The compaction kernel's arguments: int64 slots, the path padded to 16 int32 entries, the accepted count."""
    return (torch.tensor(slots, dtype=torch.int64), torch.tensor(path + [-1] * (16 - len(path)), dtype=torch.int32),
            torch.tensor([len(path) - 1], dtype=torch.int32))


def test_compaction_moves_the_accepted_nodes_next_to_the_context():
    rng = random.Random(6)
    moved = set()
    for dtype in (torch.float32, torch.bfloat16):
        for _ in range(8):
            cache = torch.randn(CACHE_SHAPE).to(dtype)
            slots, path = rng.sample(range(SLOTS), 16), random_path(rng)
            want = fakes.moved_cache(cache, slots, path)
            by_reference, by_kernel = cache.clone(), cache.clone()
            ops.compact_reference(by_reference, slots, path)
            compact_kv(by_kernel, *path_tensors(slots, path), device_type="cpu")
            assert torch.equal(by_reference, want) and torch.equal(by_kernel, want)
            moved.add(len(path) - 1)
    assert len(moved) > 5, moved


def test_compaction_checks_its_arguments():
    for path in ((0,), (0, 1), (0, 1, 3, 4), (0, 5, 9, 15), tuple(range(16))):
        assert ops.validate_path(path) == path
    for path in ((), (1,), (0, 2, 2), (0, 1, 0), (0, 3, 2), tuple(range(17))):
        fakes.raises(ValueError, ops.validate_path, path)
    cache = torch.zeros(CACHE_SHAPE)
    fakes.raises(ValueError, ops.compact_reference, cache[0], list(range(16)), (0, 1))
    fakes.raises(ValueError, ops.compact_reference, cache, [5, -1, 7], (0, 1))      # no slot behind the accepted node
    slots, path, accepted = path_tensors(list(range(16)), [0, 1])
    good = dict(cache=cache, slots=slots, path=path, accepted=accepted)
    for bad in (dict(cache=cache.double()), dict(cache=cache[0]), dict(slots=slots.to(torch.int32)),
                dict(slots=slots[:8]), dict(path=path.to(torch.int64)), dict(path=path[:8]),
                dict(accepted=accepted.repeat(2))):
        arguments = {**good, **bad}
        fakes.raises(ValueError, compact_kv, arguments["cache"], arguments["slots"], arguments["path"],
                     arguments["accepted"], device_type="cpu")
    fakes.raises(ValueError, compact_kv, cache, slots, path, accepted)             # the engine's caches are on the GPU


# ---- the runner hooks -----------------------------------------------------------------------------------------------
def request_step(spec, rng, n=None, **options):
    """A step of the request "r" that schedules the first ``n`` rows of ``spec`` at position ``CTX``."""
    n = len(spec.tok) if n is None else n
    rows = [dict(rid="r", tokens=list(spec.tok[:n]), ctx=CTX, slots=rng.sample(range(SLOTS), 16))]
    return rows, fakes.step_runner(rows, **options)


def no_stock_sampler(*args):
    raise AssertionError("vLLM's sampler must not verify a staged tree")


def test_tree_pass_from_the_offer_to_the_sampler_output():
    from vllm.v1.outputs import SamplerOutput
    rng = random.Random(7)
    accepted = set()
    for trial in range(30):
        spec = fakes.random_tree(rng)
        n = 16 if trial % 3 else rng.choice((2, 5, 9, 12))             # vLLM sometimes trims the drafts
        staged = ops.scheduled_prefix(spec, spec.tok[:n], spec.tok[1:n])
        rows, runner = request_step(spec, rng, n=n)
        caches = [torch.randn(CACHE_SHAPE) for _ in range(2)]           # two decoder layers
        before, sequential = [cache.clone() for cache in caches], runner.positions.clone()
        with fakes.cpu_verification(caches):
            verifier = fakes.make_verifier(runner)
            verifier.offer("r", spec)
            verifier.after_prepare(fakes.scheduler_output(rows), [n], object())
            # rotary positions follow the depth; the tokens keep their sequential KV slots
            assert runner.positions[:n].tolist() == [CTX + depth for depth in spec.depth[:n]]
            assert torch.equal(runner.positions[n:], sequential[n:])
            assert TREE_STAGE.rows == {0: spec.parent[:n]} and not verifier.pending
            assert verifier.current == ("r", 0, staged) and verifier.mode == "greedy"
            assert TREE_STAGE.consume(1, n) == {0: spec.parent[:n]}     # the attention builder takes the masks
            top1 = fakes.model_top1(staged, rng)
            output = verifier.sample(fakes.logits_for(top1), object(), no_stock_sampler)
        emitted = fakes.sequential_decode(staged, top1)
        assert isinstance(output, SamplerOutput) and output.logprobs_tensors is None
        assert output.sampled_token_ids.tolist() == [list(emitted) + [-1] * (16 - len(emitted))]
        path = ops.walk_reference(top1, staged.parent, staged.acc_tok, staged.n_valid)[1]
        for cache, earlier in zip(caches, before):                      # every layer's accepted keys and values moved
            assert torch.equal(cache, fakes.moved_cache(earlier, rows[0]["slots"], path))
        assert verifier.current is None
        assert verifier.take_passes("r") == dict(prefill=0, tree=1, chain=0, plain=0)
        assert verifier.take_passes("r") == {}
        accepted.add(len(path) - 1)
    assert len(accepted) > 5, accepted


def test_passes_without_a_staged_tree_go_to_vllms_sampler():
    rng = random.Random(8)
    spec = fakes.random_tree(rng)
    other = list(spec.tok[:15]) + [spec.tok[15] + 1]
    cases = [("chain", list(spec.tok), None, ()),               # drafts without an offered tree
             ("chain", other, spec, ()),                        # the scheduled drafts are not the offered tree
             ("plain", list(spec.tok[:1]), None, ()),           # no drafts
             ("plain", list(spec.tok[:1]), spec, ()),           # the offered drafts were not scheduled
             ("prefill", list(spec.tok), None, ("r",))]         # the request still computes its prompt
    for kind, tokens, offer, prefilling in cases:
        rows = [dict(rid="r", tokens=tokens, ctx=CTX, slots=list(range(16)))]
        runner = fakes.step_runner(rows, prefilling=prefilling)
        sequential = runner.positions.clone()
        verifier = fakes.make_verifier(runner)
        if offer is not None:
            verifier.offer("r", offer)
        verifier.after_prepare(fakes.scheduler_output(rows), [len(tokens)], object())
        assert verifier.current is None and not TREE_STAGE.rows and not verifier.pending
        assert torch.equal(runner.positions, sequential)
        logits, metadata, calls = fakes.logits_for(tokens), object(), []
        assert verifier.sample(logits, metadata, lambda *args: calls.append(args) or "vLLM's output") == "vLLM's output"
        assert len(calls) == 1 and calls[0][0] is logits and calls[0][1] is metadata
        assert verifier.take_passes("r") == {**dict(prefill=0, tree=0, chain=0, plain=0), kind: 1}, kind


def staged_pass(rng, **options):
    """A verifier whose tree is staged and whose attention masks were taken; returns (verifier, runner, logits)."""
    spec = fakes.random_tree(rng)
    rows, runner = request_step(spec, rng, **options)
    verifier = fakes.make_verifier(runner)
    verifier.offer("r", spec)
    verifier.after_prepare(fakes.scheduler_output(rows), [16], object())
    TREE_STAGE.consume(1, 16)
    return verifier, runner, fakes.logits_for(fakes.model_top1(spec, rng))


def test_refusals_before_the_forward_pass():
    rng = random.Random(9)
    spec = fakes.random_tree(rng)

    def refused(draft_logits=True, prepare=None, **options):
        rows, runner = request_step(spec, rng, **options)
        if prepare is not None:
            prepare(runner)
        verifier = fakes.make_verifier(runner)
        verifier.offer("r", spec)
        sequential = runner.positions.clone()
        error = fakes.raises(RuntimeError, verifier.after_prepare, fakes.scheduler_output(rows), [16],
                             object() if draft_logits else None)
        assert torch.equal(runner.positions, sequential)                # nothing was offset
        return str(error)
    assert "greedy" in refused(params={"r": fakes.greedy_params(temperature=0.7)})
    assert "greedy" in refused(metadata=fakes.sampling_metadata(max_num_logprobs=5))
    assert "speculative" in refused(draft_logits=False)                 # vLLM prepared no draft logits to verify
    assert "synchronous" in refused(prepare=lambda runner: setattr(runner, "use_async_scheduling", True))
    assert "RoPE" in refused(prepare=lambda runner: setattr(runner, "uses_xdrope_dim", 4))
    assert "KV group" in refused(prepare=lambda runner: runner.kv_cache_config.kv_cache_groups.append(object()))
    # one offer per request and step
    rows, runner = request_step(spec, rng)
    verifier = fakes.make_verifier(runner)
    verifier.offer("r", spec)
    fakes.raises(RuntimeError, verifier.offer, "r", spec)
    # an offer is for the next step only: a step without the request leaves it stale
    elsewhere = [dict(rid="another", tokens=[5], ctx=CTX, slots=[3])]
    verifier.runner = fakes.step_runner(elsewhere)
    verifier.after_prepare(fakes.scheduler_output(elsewhere), [1], None)
    verifier.runner = runner
    error = fakes.raises(RuntimeError, verifier.after_prepare, fakes.scheduler_output(rows), [16], object())
    assert "stale" in str(error)
    # an engine that serves one request per pass does not stage trees for several
    two = [dict(rid=rid, tokens=list(spec.tok), ctx=CTX, slots=list(range(16))) for rid in ("r", "s")]
    verifier = fakes.make_verifier(fakes.step_runner(two))
    assert verifier.batch is False
    verifier.offer("r", spec)
    error = fakes.raises(RuntimeError, verifier.after_prepare, fakes.scheduler_output(two), [16, 16], object())
    assert "max_num_seqs > 1" in str(error)
    # the tree of a pass in flight cannot be withdrawn; a waiting offer can
    verifier, _, _ = staged_pass(rng)
    fakes.raises(RuntimeError, verifier.clear_request, "r")
    verifier = fakes.make_verifier(runner)
    verifier.offer("r", spec)
    verifier.clear_request("r")
    assert not verifier.pending


def test_refusals_after_the_forward_pass():
    rng = random.Random(10)
    cache = torch.zeros(CACHE_SHAPE)
    with fakes.cpu_verification([cache]):
        spec = fakes.random_tree(rng)
        rows, runner = request_step(spec, rng)
        verifier = fakes.make_verifier(runner)
        verifier.offer("r", spec)
        verifier.after_prepare(fakes.scheduler_output(rows), [16], object())
        logits = fakes.logits_for(fakes.model_top1(spec, rng))
        # the attention builder never took the masks: the forward pass was not a tree pass
        assert "unconsumed" in str(fakes.raises(RuntimeError, verifier.sample, logits, object(), no_stock_sampler))
        verifier, runner, logits = staged_pass(rng)
        fakes.raises(RuntimeError, verifier.sample, logits[:8], object(), no_stock_sampler)     # one row per node
        fakes.raises(RuntimeError, verifier.sample, logits, None, no_stock_sampler)
        runner.input_batch.sampling_metadata = fakes.sampling_metadata(no_penalties=False)
        assert "changed" in str(fakes.raises(RuntimeError, verifier.sample, logits, object(), no_stock_sampler))
    # every decoder layer must be an EchoTree attention layer with the split path
    from vllm.v1.attention.backend import AttentionType
    foreign = SimpleNamespace(impl=SimpleNamespace(attn_type=AttentionType.DECODER, _split_ok=True), kv_cache=cache)
    for layers in ({}, fakes.decoder_layers([cache], split_ok=False), {"layer": foreign}):
        with fakes.cpu_verification(None, layers=layers):
            verifier, _, logits = staged_pass(rng)
            fakes.raises(RuntimeError, verifier.sample, logits, object(), no_stock_sampler)


# ---- M-RoPE ---------------------------------------------------------------------------------------------------------
def test_mrope_decode_positions_are_three_equal_runs():
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    for ctx, n in ((40, 1), (3000, 16), (17, 5)):
        rows = np.full((3, n + 3), -7, dtype=np.int64)          # as vLLM fills them for completion tokens
        MRotaryEmbedding.get_next_input_positions_tensor(out=rows, out_offset=0, mrope_position_delta=MROPE_DELTA,
                                                         context_len=ctx, num_new_tokens=n)
        assert ops.check_mrope_decode_rows(rows[:, :n]) == MROPE_DELTA + ctx
        runner = fakes.step_runner([dict(rid="r", tokens=[0] * n, ctx=ctx, slots=[])], mrope_delta=MROPE_DELTA)
        assert np.array_equal(runner.mrope_positions.np[:, :n], rows[:, :n])        # the stand-in has vLLM's rows
    for bad in ([[5, 6], [5, 6]], [[5, 6], [5, 7], [5, 6]], [[5, 7], [5, 7], [5, 7]], [[], [], []],
                [[9, 9, 10], [3, 3, 4], [4, 4, 5]]):            # the last: time / height / width rows of an image
        fakes.raises(RuntimeError, ops.check_mrope_decode_rows, bad)


def test_equal_mrope_rows_rotate_as_1d_rope():
    """With three equal position rows, vLLM's M-RoPE rotates queries and keys exactly as its 1D RoPE does at those
    positions, so adding ``depth - i`` to every row is the 1D tree-position rule."""
    from vllm.model_executor.custom_op import CustomOp
    saved = CustomOp.__dict__["enabled"], CustomOp.__dict__["dispatch_forward"]
    CustomOp.enabled = classmethod(lambda cls: False)           # build the layers without an engine configuration
    CustomOp.dispatch_forward = lambda self, compile_native=False: self.forward_native
    try:
        from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
        from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
        mrope = MRotaryEmbedding(128, 128, 32768, 1000000.0, True, torch.float32, mrope_section=[16, 24, 24])
        rope = RotaryEmbedding(128, 128, 32768, 1000000.0, True, torch.float32)
    finally:
        CustomOp.enabled, CustomOp.dispatch_forward = saved
    torch.manual_seed(0)
    depth = (0, 1, 1, 2, 2, 2, 3, 4)
    first = 7000 + MROPE_DELTA
    positions = torch.arange(first, first + len(depth)) + torch.tensor(ops.position_offsets(depth))
    assert positions.tolist() == [first + d for d in depth]
    q, k = torch.randn(len(depth), 28 * 128), torch.randn(len(depth), 4 * 128)
    rows = positions.unsqueeze(0).expand(3, -1).contiguous()
    q_mrope, k_mrope = mrope.forward_native(rows, q.clone(), k.clone())
    q_rope, k_rope = rope.forward_native(positions, q.clone(), k.clone())
    assert torch.equal(q_mrope, q_rope) and torch.equal(k_mrope, k_rope)
    rows[1] += 1                                                # unequal rows rotate differently
    assert not torch.equal(mrope.forward_native(rows, q.clone(), k.clone())[0], q_rope)


def test_mrope_tree_pass_offsets_all_three_rows():
    rng = random.Random(11)
    for trial in range(20):
        spec = fakes.random_tree(rng)
        n = 16 if trial % 2 else rng.choice((2, 3, 6))
        rows, runner = request_step(spec, rng, n=n, mrope_delta=MROPE_DELTA)
        buffer = runner.mrope_positions
        device, host, sequential = buffer.gpu.clone(), buffer.cpu.clone(), runner.positions.clone()
        verifier = fakes.make_verifier(runner)
        verifier.offer("r", spec)
        verifier.after_prepare(fakes.scheduler_output(rows), [n], object())
        assert verifier.current is not None
        for axis in range(3):                                   # every row: the position of the node's depth
            assert buffer.gpu[axis, :n].tolist() == [MROPE_DELTA + CTX + depth for depth in spec.depth[:n]]
        assert torch.equal(buffer.gpu[:, n:], device[:, n:]) and torch.equal(buffer.cpu, host)
        assert runner.positions[:n].tolist() == [CTX + depth for depth in spec.depth[:n]]
        assert torch.equal(runner.positions[n:], sequential[n:])
    rows, runner = request_step(spec, rng, mrope_delta=MROPE_DELTA)     # no tree offered: nothing is offset
    device = runner.mrope_positions.gpu.clone()
    verifier = fakes.make_verifier(runner)
    verifier.after_prepare(fakes.scheduler_output(rows), [16], object())
    assert verifier.current is None and torch.equal(runner.mrope_positions.gpu, device)


def test_mrope_tree_pass_refuses_image_positions():
    rng = random.Random(12)
    spec = fakes.random_tree(rng)
    rows, runner = request_step(spec, rng, mrope_delta=MROPE_DELTA)
    runner.mrope_positions.np[1, 2] += 5                        # the rows differ, as they do over an image
    runner.mrope_positions.gpu.copy_(runner.mrope_positions.cpu)
    device, sequential = runner.mrope_positions.gpu.clone(), runner.positions.clone()
    verifier = fakes.make_verifier(runner)
    verifier.offer("r", spec)
    error = fakes.raises(RuntimeError, verifier.after_prepare, fakes.scheduler_output(rows), [16], object())
    assert "M-RoPE" in str(error)
    assert torch.equal(runner.mrope_positions.gpu, device) and torch.equal(runner.positions, sequential)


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
