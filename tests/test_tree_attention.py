"""The tree attention backend, on the CPU.

* which batches take the split path (uniform speculative decodes), and the buffers the path reads: context
  lengths and one ancestor mask per new row;
* the tree stage: the runner stages a tree for a step, the metadata builder takes it once;
* the metadata builder: split fields for eligible batches, vLLM's own metadata for all others, and no silent
  chain pass for a staged tree;
* the forward routing: vLLM's own attention, the split path, or a refusal;
* the split forward equals plain attention of every new row over its request's context and its own ancestors,
  which is what decoding the row's root path token by token computes.

The ancestor-attention kernel runs under Triton's interpreter. CPU stand-ins replace the two CUDA operations of
vLLM that the split forward calls (context attention over the paged cache, and the merge of two partial results).
"""
import contextlib
import dataclasses
import math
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

import torch  # noqa: E402
import vllm.v1.attention.backends.flash_attn as flash_attn  # noqa: E402
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.vllm import tree as ops  # noqa: E402
from echotree.vllm.attention import (TREE_STAGE, EchoTreeAttentionImpl, EchoTreeMetadataBuilder,  # noqa: E402
                                     SplitBuffers, SplitMetadata, TreeStage, real_rows)
from echotree.vllm.kernels import ancestor_attention  # noqa: E402


# ---- eligibility, buffers, the tree stage ---------------------------------------------------------------------------
def test_split_path_takes_uniform_speculative_decodes():
    for batch, tokens, queries in ((1, 16, 16), (2, 32, 16), (8, 128, 16), (1, 2, 2), (1, 64, 64)):
        assert ops.shape_eligible(batch, tokens, queries, speculative=True)
    for batch, tokens, queries in ((1, 1, 1),           # a one-token decode
                                   (2, 30, 16),         # requests with different numbers of tokens
                                   (1, 65, 65),         # more rows than an ancestor mask has bits
                                   (0, 0, 0)):
        assert not ops.shape_eligible(batch, tokens, queries, speculative=True)
    assert not ops.shape_eligible(1, 16, 16, speculative=False)
    for flag in (dict(causal=False), dict(cascade=True), dict(dcp_world_size=2), dict(batch_invariant=True),
                 dict(prefilling=True)):
        assert not ops.shape_eligible(1, 16, 16, speculative=True, **flag), flag


def test_buffers_hold_context_lengths_and_ancestor_masks():
    spec = fakes.random_tree(random.Random(1))
    buffers = SplitBuffers(4, "cpu")
    buffers.refresh(torch.tensor([500, 3, 9000], dtype=torch.int32), 3, 16, {1: spec.parent})
    assert buffers.ctx_lens[:3].tolist() == [484, 0, 8984]          # tokens before the new rows, never negative
    chain = list(ops.chain_ancestors(16))
    assert buffers.ancestors[0, :16].tolist() == chain              # a request without a tree: causal rows
    assert buffers.ancestors[1, :16].tolist() == list(spec.anc)
    assert buffers.ancestors[2, :16].tolist() == chain
    assert buffers.cu_table[1, :4].tolist() == [0, 1, 2, 3]         # one folded query per request
    buffers.refresh(torch.tensor([500, 300], dtype=torch.int32), 2, 64, None)
    assert buffers.ancestors[1].tolist() == list(ops.chain_ancestors(64)) and buffers.ancestors[1, 63] == -1
    fakes.raises(ValueError, buffers.refresh, torch.zeros(5, dtype=torch.int32), 5, 16)
    fakes.raises(ValueError, buffers.refresh, torch.zeros(1, dtype=torch.int32), 1, 65)
    fakes.raises(ValueError, SplitBuffers, 0, "cpu")


def test_tree_stage_is_filled_for_one_step_and_taken_once():
    spec = fakes.random_tree(random.Random(2))
    stage = TreeStage()
    assert stage.consume(1, 16) is None                             # nothing staged: a chain pass
    stage.begin_step(0)
    stage.stage(0, spec.parent, step_id=0, n_valid=spec.n_valid)
    fakes.raises(ValueError, stage.stage, 0, spec.parent, step_id=0)            # one tree per batch row
    fakes.raises(ValueError, stage.stage, -1, spec.parent, step_id=0)
    fakes.raises(RuntimeError, stage.stage, 1, spec.parent, step_id=1)          # not the current step
    fakes.raises(RuntimeError, stage.consume, 1, 8)                 # the batch has another shape than the tree
    assert stage.consume(1, 16) == {0: spec.parent} and stage.consumed
    fakes.raises(RuntimeError, stage.consume, 1, 16)                # taken twice: no new step began
    fakes.raises(RuntimeError, stage.stage, 1, spec.parent, step_id=0)
    fakes.raises(ValueError, stage.begin_step, 0)                   # step ids increase
    stage.begin_step(3)
    assert stage.rows == {} and not stage.consumed and stage.step_id == 3


def test_staged_parents_are_checked():
    assert ops.check_tree_rows([-1, 0, 0, 1, 0], 4) == (-1, 0, 0, 1, 0)        # row 4 is padding
    assert ops.check_tree_rows([-1, 0, 1, 1], 2) == (-1, 0, 1, 1)
    for parents, n_valid in (([0, 0], 2),                           # the root has no parent
                             ([-1, 1], 2),                          # a parent comes before its children
                             ([-1, 0, 0, 1, 0], 5),                 # real rows are ordered by depth
                             ([-1], 0), ([-1, 0], 3), ([-1, 0], True), ([-1, 0.0], 2), ([-1] + [0] * 64, 2)):
        fakes.raises(ValueError, ops.check_tree_rows, parents, n_valid)


def test_padded_rows_do_not_count_as_prefilling():
    batch = SimpleNamespace(query_start_loc_cpu=torch.tensor([0, 16, 32, 32, 32], dtype=torch.int32))
    stale = torch.tensor([False, False, True, True])                # rows 2 and 3 schedule no token
    assert not bool(real_rows(stale, batch).any())
    assert bool(real_rows(torch.tensor([True, False, False, False]), batch).any())
    assert torch.equal(real_rows(stale, SimpleNamespace()), stale)  # without query starts every row counts


# ---- the metadata builder -------------------------------------------------------------------------------------------
def vllm_metadata(self, common_prefix_len, common_attn_metadata, fast_build=False):
    """Stands in for ``FlashAttentionMetadataBuilder.build``: vLLM's metadata of the batch."""
    batch = common_attn_metadata
    return FlashAttentionMetadata(
        num_actual_tokens=batch.num_actual_tokens, max_query_len=batch.max_query_len,
        query_start_loc=torch.zeros(1), max_seq_len=int(batch.seq_lens.max()), seq_lens=batch.seq_lens,
        block_table=torch.zeros((batch.num_reqs, 4), dtype=torch.int32),
        slot_mapping=torch.zeros(batch.num_actual_tokens, dtype=torch.int64), use_cascade=batch.cascade,
        common_prefix_len=common_prefix_len, cu_prefix_query_lens=None, prefix_kv_lens=None, suffix_kv_lens=None,
        causal=batch.causal)


def batch_of(requests, queries, seq_lens, *, tokens=None, prefilling=None, causal=True, cascade=False):
    """vLLM's common attention metadata of a batch: ``requests`` requests with at most ``queries`` new tokens."""
    return SimpleNamespace(num_reqs=requests, num_actual_tokens=requests * queries if tokens is None else tokens,
                           max_query_len=queries, seq_lens=torch.tensor(seq_lens, dtype=torch.int32), causal=causal,
                           cascade=cascade,
                           is_prefilling=None if prefilling is None else torch.tensor(prefilling, dtype=torch.bool))


@contextlib.contextmanager
def builder_for_step(step, speculative=True):
    """An ``EchoTreeMetadataBuilder`` over vLLM's (stand-in) builder, with the tree stage at a new step."""
    saved = flash_attn.FlashAttentionMetadataBuilder.build
    flash_attn.FlashAttentionMetadataBuilder.build = vllm_metadata
    try:
        builder = object.__new__(EchoTreeMetadataBuilder)
        builder.speculative, builder.dcp_world_size = speculative, 1
        builder.buffers, builder.stage = SplitBuffers(8, "cpu"), TREE_STAGE
        TREE_STAGE.__init__()
        TREE_STAGE.begin_step(step)
        yield builder
    finally:
        flash_attn.FlashAttentionMetadataBuilder.build = saved


def test_builder_adds_the_split_fields_to_eligible_batches():
    spec = fakes.random_tree(random.Random(3))
    chain = list(ops.chain_ancestors(16))
    with builder_for_step(5) as builder:
        TREE_STAGE.stage(1, spec.parent, step_id=5, n_valid=spec.n_valid)
        metadata = builder.build(0, batch_of(2, 16, [516, 30016], prefilling=[False, False]))
        assert type(metadata) is SplitMetadata and (metadata.split_b, metadata.split_n) == (2, 16)
        assert metadata.ctx_lens.tolist() == [500, 30000] and metadata.fold_cu.tolist() == [0, 1, 2]
        assert metadata.ancestors[0, :16].tolist() == chain and metadata.ancestors[1, :16].tolist() == list(spec.anc)
        assert metadata.has_tree and metadata.step_id == 5 and TREE_STAGE.consumed
        assert (metadata.num_actual_tokens, metadata.max_query_len, metadata.causal) == (32, 16, True)    # vLLM's own
    with builder_for_step(6) as builder:                # no tree staged: the same path with causal rows
        metadata = builder.build(0, batch_of(1, 7, [107]))
        assert type(metadata) is SplitMetadata and not metadata.has_tree and metadata.ctx_lens.tolist() == [100]
        assert metadata.ancestors[0, :7].tolist() == chain[:7] and (metadata.split_b, metadata.split_n) == (1, 7)
    with builder_for_step(7) as builder:                # fewer tokens than new rows in the sequence
        assert builder.build(0, batch_of(1, 16, [10])).ctx_lens.tolist() == [0]


def test_builder_leaves_other_batches_to_vllm():
    spec = fakes.random_tree(random.Random(4))
    others = [batch_of(1, 16, [516], prefilling=[True]),            # a prefill chunk of 16 tokens
              batch_of(1, 1, [501]),                                # a one-token decode
              batch_of(2, 16, [516, 507], tokens=23),               # requests with different numbers of tokens
              batch_of(1, 4096, [4096], prefilling=[True]),
              batch_of(1, 16, [516], causal=False), batch_of(1, 16, [516], cascade=True)]
    for batch in others:
        with builder_for_step(1) as builder:
            assert type(builder.build(0, batch)) is FlashAttentionMetadata
        with builder_for_step(2) as builder:            # a staged tree must not become a chain pass silently
            TREE_STAGE.stage(0, spec.parent, step_id=2, n_valid=spec.n_valid)
            fakes.raises(RuntimeError, builder.build, 0, batch)
    with builder_for_step(1, speculative=False) as builder:
        assert type(builder.build(0, batch_of(1, 16, [516]))) is FlashAttentionMetadata
    with builder_for_step(3) as builder:                # eligible, but not the shape the tree was staged for
        TREE_STAGE.stage(0, spec.parent[:8], step_id=3, n_valid=min(spec.n_valid, 8))
        fakes.raises(RuntimeError, builder.build, 0, batch_of(1, 16, [516]))


# ---- the forward routing --------------------------------------------------------------------------------------------
def split_metadata(split_n=16, has_tree=False, step_id=None):
    base = vllm_metadata(None, 0, batch_of(1, 16, [116]))
    metadata = SplitMetadata(**{field.name: getattr(base, field.name)
                                for field in dataclasses.fields(FlashAttentionMetadata)})
    metadata.split_b, metadata.split_n, metadata.has_tree = 1, split_n, has_tree
    metadata.step_id = TREE_STAGE.step_id if step_id is None else step_id
    return metadata


def test_forward_routing():
    saved = flash_attn.FlashAttentionImpl.forward
    flash_attn.FlashAttentionImpl.forward = lambda self, *args: "vLLM's attention"
    TREE_STAGE.__init__()
    TREE_STAGE.begin_step(4)
    try:
        def forward(metadata, *, split_ok=True, output="buffer", output_scale=None):
            impl, calls = object.__new__(EchoTreeAttentionImpl), []
            impl._split_ok = split_ok
            impl._forward_split = lambda *args: calls.append(args)
            buffer = torch.zeros(1) if output == "buffer" else None
            result = impl.forward(None, "q", "k", "v", torch.zeros((2, 1)), metadata, buffer, output_scale, None)
            if calls:                                   # the split path fills and returns the caller's buffer
                assert result is buffer and calls[0][:3] == ("q", "k", "v") and calls[0][5] is buffer
                assert calls[0][6] is metadata
                return "split"
            return result
        assert forward(vllm_metadata(None, 0, batch_of(1, 16, [116]))) == "vLLM's attention"
        assert forward(None) == "vLLM's attention"
        assert forward(split_metadata()) == "split" and forward(split_metadata(2)) == "split"
        assert forward(split_metadata(has_tree=True)) == "split"
        for split_n in (0, 1):                          # nothing to split
            assert forward(split_metadata(split_n)) == "vLLM's attention"
        assert forward(split_metadata(), split_ok=False) == "vLLM's attention"
        assert forward(split_metadata(), output_scale=torch.ones(1)) == "vLLM's attention"
        # a tree is never attended causally: without the split path, or with masks of another step, it is refused
        for refused in (dict(split_ok=False), dict(output_scale=torch.ones(1))):
            fakes.raises(RuntimeError, forward, split_metadata(has_tree=True), **refused)
        fakes.raises(RuntimeError, forward, split_metadata(1, has_tree=True))
        fakes.raises(RuntimeError, forward, split_metadata(has_tree=True, step_id=3))
        fakes.raises(RuntimeError, forward, split_metadata(), output=None)       # the caller's buffer is required
    finally:
        flash_attn.FlashAttentionImpl.forward = saved


# ---- the split forward ----------------------------------------------------------------------------------------------
def context_attention(*, q, k, v, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k, block_table, softmax_scale,
                      causal, window_size, softcap, return_softmax_lse, fa_version, num_splits):
    """Stands in for vLLM's ``flash_attn_varlen_func`` as the split forward calls it: one row of folded query
    heads per request, attending the first ``seqused_k`` tokens of the request's paged cache, not causal.
    Returns the outputs [requests, heads, dim] and the log-sum-exp of the scores [heads, requests]; an empty
    context gives zeros and +inf."""
    assert max_seqlen_q == 1 and not causal and return_softmax_lse and fa_version == 2 and num_splits == 0
    assert max_seqlen_k == 32768 and list(window_size) == [-1, -1] and softcap == 0.
    requests, heads, dim = q.shape
    block, kv_heads = k.shape[1], k.shape[2]
    assert torch.equal(cu_seqlens_q.to(torch.int64), torch.arange(requests + 1))
    out = torch.zeros((requests, heads, dim), dtype=q.dtype)
    lse = torch.full((heads, requests), math.inf, dtype=torch.float32)
    for r in range(requests):
        slots = [int(block_table[r, t // block]) * block + t % block for t in range(int(seqused_k[r]))]
        if not slots:
            continue
        keys, values = k.reshape(-1, kv_heads, dim)[slots].float(), v.reshape(-1, kv_heads, dim)[slots].float()
        for head in range(heads):
            kv_head = head // (heads // kv_heads)
            scores = (keys[:, kv_head] @ q[r, head].float()) * softmax_scale
            out[r, head] = (torch.softmax(scores, dim=0) @ values[:, kv_head]).to(q.dtype)
            lse[head, r] = torch.logsumexp(scores, dim=0)
    return out, lse


def merge_partial_attention(output, prefix_output, prefix_lse, suffix_output, suffix_lse, output_lse=None):
    """Stands in for vLLM's ``merge_attn_states``: two attention results over disjoint key sets, each with the
    log-sum-exp of its scores, combine into the attention over the union of the sets."""
    weights = torch.softmax(torch.stack([prefix_lse.T.float(), suffix_lse.T.float()]), dim=0)       # [2, tokens, heads]
    output.copy_((prefix_output.float() * weights[0, ..., None] + suffix_output.float() * weights[1, ..., None])
                 .to(output.dtype))


@contextlib.contextmanager
def cpu_attention_ops():
    import vllm.v1.attention.backends.fa_utils as fa_utils
    import vllm.v1.attention.ops.merge_attn_states as merge
    missing = object()                  # vLLM defines the context attention only where it finds a CUDA platform
    saved = getattr(fa_utils, "flash_attn_varlen_func", missing), merge.merge_attn_states
    fa_utils.flash_attn_varlen_func, merge.merge_attn_states = context_attention, merge_partial_attention
    try:
        yield
    finally:
        merge.merge_attn_states = saved[1]
        if saved[0] is missing:
            del fa_utils.flash_attn_varlen_func
        else:
            fa_utils.flash_attn_varlen_func = saved[0]


def split_case(generator, requests, queries, ctx_lens, trees):
    """Inputs of one split forward: ``requests`` requests with ``queries`` new rows each; request r has
    ``ctx_lens[r]`` context tokens in its own blocks of the paged cache; ``trees``: {request: parents}, the other
    requests are chains."""
    kv_heads, group, dim, block, blocks = 2, 2, 128, 16, 24
    table = torch.randperm(blocks, generator=generator).view(requests, blocks // requests).to(torch.int32)
    masks = torch.zeros((requests, 64), dtype=torch.int64)
    for r in range(requests):
        rows = ops.tree_ancestors(trees[r]) if r in trees else ops.chain_ancestors(queries)
        masks[r, :queries] = torch.tensor(rows)

    def random(*shape):
        return torch.randn(shape, generator=generator)
    return dict(requests=requests, queries=queries, group=group, scale=dim ** -0.5,
                query=random(requests * queries, kv_heads * group, dim), key=random(requests * queries, kv_heads, dim),
                value=random(requests * queries, kv_heads, dim), kv_cache=random(2, blocks, block, kv_heads, dim),
                block_table=table, ctx_lens=torch.tensor(ctx_lens, dtype=torch.int32), ancestors=masks)


def plain_attention(case):
    """Attention of every new row over its request's context tokens and over its ancestors among the new rows
    (itself included), computed row by row in float64."""
    queries, group, block = case["queries"], case["group"], case["kv_cache"].shape[2]
    keys, values = (cache.reshape(-1, cache.shape[-2], cache.shape[-1]).double() for cache in case["kv_cache"])
    out = torch.zeros(case["query"].shape, dtype=torch.float64)
    for r in range(case["requests"]):
        context = torch.tensor([int(case["block_table"][r, t // block]) * block + t % block
                                for t in range(int(case["ctx_lens"][r]))], dtype=torch.long)
        for i in range(queries):
            seen = torch.tensor([r * queries + j for j in range(queries) if (int(case["ancestors"][r, i]) >> j) & 1])
            for head in range(case["query"].shape[1]):
                kv_head = head // group
                k = torch.cat([keys[context, kv_head], case["key"][seen, kv_head].double()])
                v = torch.cat([values[context, kv_head], case["value"][seen, kv_head].double()])
                scores = (k @ case["query"][r * queries + i, head].double()) * case["scale"]
                out[r * queries + i, head] = torch.softmax(scores, dim=0) @ v
    return out


def test_split_forward_equals_attention_over_context_and_ancestors():
    rng, generator = random.Random(5), torch.Generator().manual_seed(5)
    bushy = (-1, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10)          # the parents of a tree with 15 nodes
    tree = fakes.random_tree(rng).parent
    small = fakes.random_tree(rng, rows=7).parent
    cases = [split_case(generator, 1, 16, [37], {0: bushy}),
             split_case(generator, 1, 16, [0], {0: tree}),              # no context yet
             split_case(generator, 1, 16, [300], {}),                   # a chain: causal rows
             split_case(generator, 1, 7, [129], {0: small}),            # drafts trimmed to 7 rows
             split_case(generator, 2, 16, [150, 21], {1: tree}),        # two requests: a chain and a tree
             split_case(generator, 3, 7, [5, 0, 100], {0: small, 2: small})]
    with cpu_attention_ops():
        for case in cases:
            impl = object.__new__(EchoTreeAttentionImpl)
            impl.num_kv_heads, impl.num_queries_per_kv, impl.head_size = 2, case["group"], 128
            impl.scale = case["scale"]
            metadata = SimpleNamespace(split_b=case["requests"], split_n=case["queries"], ctx_lens=case["ctx_lens"],
                                       fold_cu=torch.arange(case["requests"] + 1, dtype=torch.int32),
                                       block_table=case["block_table"], ancestors=case["ancestors"])
            output = torch.zeros_like(case["query"])
            key_cache, value_cache = case["kv_cache"].unbind(0)
            impl._forward_split(case["query"], case["key"], case["value"], key_cache, value_cache, output, metadata)
            want = plain_attention(case)
            assert torch.allclose(output.double(), want, rtol=1e-4, atol=1e-5), (output.double() - want).abs().max()
    # the masks matter: with causal rows, the nodes of the first tree would attend their siblings too
    causal = torch.zeros((1, 64), dtype=torch.int64)
    causal[0, :16] = torch.tensor(ops.chain_ancestors(16))
    siblings = (plain_attention({**cases[0], "ancestors": causal}) - plain_attention(cases[0])).abs().amax(dim=(1, 2))
    assert siblings[:2].max() < 1e-9 and siblings[2:].min() > 1e-3     # rows 0 and 1 have no earlier sibling


def test_ancestor_attention_checks_its_arguments():
    q, k = torch.zeros((16, 4, 128)), torch.zeros((16, 2, 128))
    out, lse, masks = torch.zeros_like(q), torch.zeros((4, 16)), torch.zeros((1, 64), dtype=torch.int64)

    def refused(q=q, k=k, masks=masks, queries=16, batch=1):
        fakes.raises(ValueError, ancestor_attention, q, k, k, out, lse, masks, batch=batch, queries=queries, scale=1.0)
    refused(queries=65)
    refused(masks=masks.to(torch.int32))
    refused(masks=masks[0])
    refused(batch=2)                                    # more requests than mask rows
    refused(masks=masks[:, :8])                         # fewer mask columns than new rows
    refused(q=torch.zeros((8, 4, 128)))                 # fewer query rows than batch * queries
    refused(q=torch.zeros((16, 3, 128)))                # query heads must be a multiple of the KV heads
    refused(q=torch.zeros((16, 4, 64)), k=torch.zeros((16, 2, 64)))        # head size 128 only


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
