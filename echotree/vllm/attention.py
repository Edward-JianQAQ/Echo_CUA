"""Split-KV "ancestor" attention as vLLM 0.19's FLASH_ATTN backend (decoder layers).

One attention backend serves every batch:

* **Ineligible batches** (prefill chunks, 1-token decodes, anything that is not a uniform speculative batch):
  the builder returns vLLM's own ``FlashAttentionMetadata`` and the impl runs vLLM's own FA2 forward, unchanged.
* **Eligible batches** (B requests x N queries each, 2 <= N <= 64, speculative decode, not prefilling): the
  builder adds ``ctx_lens = seq_lens - N`` and the per-row ancestor bitmasks (chain rows, or the staged trees),
  and every decoder layer computes
  (a) FA2 over the paged context with the N*G query heads folded per KV head
      (``max_seqlen_q=1, causal=False, seqused_k=ctx_lens, max_seqlen_k=32768, num_splits=0``),
  (b) the Triton ancestor kernel over the N new rows (each row sees its ancestors only),
  (c) vLLM's ``merge_attn_states`` of the two partial results.
  Keys and values reach the cache through vLLM's separate ``do_kv_cache_update`` (not overridden).

The builder runs outside CUDA graphs. The FULL graph of the 16-token decode is captured with chain masks; when
it runs, it reads whatever masks the builder copied into the persistent buffer, so tree and chain passes run
the identical kernel sequence.
"""
import dataclasses
from typing import ClassVar

import torch
import vllm.envs as envs
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.v1.attention.backends.flash_attn import (FlashAttentionBackend, FlashAttentionImpl,
                                                   FlashAttentionMetadata, FlashAttentionMetadataBuilder)

from .kernels import ancestor_attention
from .tree import ANCESTOR_ROWS, chain_ancestors, check_tree_rows, shape_eligible, signed_word


class TreeStage:
    """The tree staged by the runner for the current step, consumed once by the builder.

    One per process (``TREE_STAGE``): the runner stages, the metadata builder (built by
    vLLM, with no reference to the runner) consumes. A staged tree that is not consumed,
    or consumed by an ineligible batch, is an error rather than a silent chain.
    """

    def __init__(self):
        self.step_id = -1
        self.rows = {}
        self.consumed = False

    def begin_step(self, step_id):
        if type(step_id) is not int or step_id <= self.step_id:
            raise ValueError("tree step ids must increase")
        self.step_id, self.rows, self.consumed = step_id, {}, False

    def stage(self, row, parents, *, step_id, n_valid=None):
        if step_id != self.step_id or self.consumed:
            raise RuntimeError("stale tree stage")
        if type(row) is not int or row < 0 or row in self.rows:
            raise ValueError("invalid/duplicate tree row")
        n_valid = len(tuple(parents)) if n_valid is None else n_valid
        self.rows[row] = check_tree_rows(parents, n_valid)

    def consume(self, batch, queries):
        if not self.rows:
            return None
        if self.consumed:
            raise RuntimeError("staged tree was already consumed: missing new runner step")
        if any(r >= batch or len(p) != queries for r, p in self.rows.items()):
            raise RuntimeError("tree stage does not match the scheduled batch/query shape")
        self.consumed = True
        return dict(self.rows)


TREE_STAGE = TreeStage()


def real_rows(prefill, cm):
    """``is_prefilling`` restricted to the rows that schedule tokens (query length > 0, ``query_start_loc_cpu``).

    Rows that a padded batch adds past the real requests keep whatever prefill flag an earlier batch left there.
    Without ``query_start_loc_cpu`` every row counts.
    """
    qsl = getattr(cm, "query_start_loc_cpu", None)
    if qsl is None:
        return prefill
    n = min(int(prefill.shape[0]), int(qsl.shape[0]) - 1)
    return prefill[:n] & ((qsl[1:n + 1] - qsl[:n]) > 0)


class SplitBuffers:
    """Persistent metadata tensors (stable addresses for CUDA graphs), refreshed by the builder."""

    def __init__(self, capacity, device):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("positive static buffer capacity required")
        self.capacity, self.device = capacity, torch.device(device)
        self.ctx_lens = torch.zeros(capacity, dtype=torch.int32, device=device)
        # Row n holds the cu_seqlens of B requests x n queries. Only row 1 (the folded FA2 call) is read.
        ar = torch.arange(capacity + 1, dtype=torch.int32, device=device)
        self.cu_table = torch.stack([ar * n for n in range(ANCESTOR_ROWS + 1)])
        self.host_chain = torch.tensor(chain_ancestors(ANCESTOR_ROWS), dtype=torch.int64)
        self.ancestors = torch.zeros((capacity, ANCESTOR_ROWS), dtype=torch.int64, device=device)
        self.host_ancestors = torch.zeros((capacity, ANCESTOR_ROWS), dtype=torch.int64,
                                          pin_memory=self.device.type == "cuda")

    def refresh(self, seq_lens, batch, queries, trees=None):
        if not 1 <= batch <= self.capacity or not 1 <= queries <= ANCESTOR_ROWS:
            raise ValueError("batch/query exceed persistent buffers")
        torch.sub(seq_lens[:batch], queries, out=self.ctx_lens[:batch])
        self.ctx_lens[:batch].clamp_(min=0)
        self.host_ancestors[:batch, :queries].copy_(self.host_chain[:queries])
        for row, parents in (trees or {}).items():
            bits = []
            for i, parent in enumerate(parents):
                bits.append(1 if i == 0 else bits[parent] | (1 << i))
            self.host_ancestors[row, :queries] = torch.tensor([signed_word(b) for b in bits], dtype=torch.int64)
        self.ancestors[:batch, :queries].copy_(self.host_ancestors[:batch, :queries], non_blocking=True)


@dataclasses.dataclass
class SplitMetadata(FlashAttentionMetadata):
    """vLLM's FA metadata plus the split-KV fields of one eligible batch."""
    split_b: int = 0
    split_n: int = 0
    ctx_lens: torch.Tensor | None = None
    fold_cu: torch.Tensor | None = None
    ancestors: torch.Tensor | None = None
    has_tree: bool = False
    step_id: int = -1


class EchoTreeMetadataBuilder(FlashAttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.speculative = vllm_config.speculative_config is not None
        if not self.speculative or vllm_config.model_config.max_model_len != 32768:
            raise RuntimeError("split backend requires speculative configuration and fixed max_model_len=32768")
        if get_flash_attn_version() != 2:
            raise RuntimeError("split attention requires FlashAttention 2")
        size = max(vllm_config.scheduler_config.max_num_seqs, self.max_cudagraph_size or 0)
        self.buffers = SplitBuffers(size, device)
        self.stage = TREE_STAGE

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        base = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if type(base) is not FlashAttentionMetadata:
            raise RuntimeError("exact native FlashAttentionMetadata required")
        cm = common_attn_metadata
        B, T, N = cm.num_reqs, cm.num_actual_tokens, cm.max_query_len
        prefill = getattr(cm, "is_prefilling", None)
        if prefill is not None and prefill.device.type != "cpu":
            raise RuntimeError("prefill classification must be a CPU batch descriptor")
        eligible = shape_eligible(B, T, N, speculative=self.speculative, causal=base.causal,
                                  cascade=base.use_cascade, dcp_world_size=self.dcp_world_size,
                                  batch_invariant=envs.VLLM_BATCH_INVARIANT,
                                  prefilling=prefill is not None and bool(real_rows(prefill, cm).any()))
        if not eligible:
            if self.stage.rows:
                raise RuntimeError("staged tree cannot use an ineligible split attention batch")
            return base
        md = SplitMetadata(**{f.name: getattr(base, f.name) for f in dataclasses.fields(FlashAttentionMetadata)})
        trees = self.stage.consume(B, N)
        self.buffers.refresh(cm.seq_lens, B, N, trees)
        md.split_b, md.split_n = B, N
        md.ctx_lens = self.buffers.ctx_lens[:B]
        md.fold_cu = self.buffers.cu_table[1, :B + 1]
        md.ancestors = self.buffers.ancestors[:B]
        md.has_tree, md.step_id = bool(trees), self.stage.step_id
        return md

    def use_cascade_attention(self, *args, **kwargs):
        return False


class EchoTreeAttentionImpl(FlashAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._split_ok = (self.attn_type == AttentionType.DECODER and self.kv_cache_dtype == "auto"
                          and self.alibi_slopes is None and tuple(self.sliding_window) == (-1, -1)
                          and not self.logits_soft_cap and self.sinks is None
                          and self.vllm_flash_attn_version == 2 and self.head_size == 128
                          and not self.batch_invariant_enabled)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None,
                output_scale=None, output_block_scale=None):
        md = attn_metadata
        if type(md) is FlashAttentionMetadata:   # ineligible batch: vLLM's own FA2 path
            return super().forward(layer, query, key, value, kv_cache, md, output, output_scale, output_block_scale)
        tree = bool(getattr(md, "has_tree", False))
        supported = self._split_ok and output_scale is None and output_block_scale is None
        if tree and (not supported or md.split_n < 2 or md.step_id != TREE_STAGE.step_id):
            raise RuntimeError("tree attention is unsupported or stale; refusing causal fallback")
        if md is None or not supported or getattr(md, "split_n", 0) < 2:
            return super().forward(layer, query, key, value, kv_cache, md, output, output_scale, output_block_scale)
        if output is None:
            raise RuntimeError("split attention requires the caller's output buffer")
        key_cache, value_cache = kv_cache.unbind(0)
        self._forward_split(query, key, value, key_cache, value_cache, output, md)
        return output

    def _forward_split(self, query, key, value, key_cache, value_cache, output, md):
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
        from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
        B, N = md.split_b, md.split_n
        T, Hkv, G, D = B * N, self.num_kv_heads, self.num_queries_per_kv, self.head_size
        q_fold = query[:T].view(B, N, Hkv, G, D).permute(0, 2, 1, 3, 4).reshape(B, Hkv * N * G, D)
        folded, folded_lse = flash_attn_varlen_func(
            q=q_fold, k=key_cache, v=value_cache, cu_seqlens_q=md.fold_cu, max_seqlen_q=1,
            seqused_k=md.ctx_lens, max_seqlen_k=32768, block_table=md.block_table,
            softmax_scale=self.scale, causal=False, window_size=[-1, -1], softcap=0.,
            return_softmax_lse=True, fa_version=2, num_splits=0)
        old_out = folded.view(B, Hkv, N, G, D).permute(0, 2, 1, 3, 4).reshape(T, Hkv * G, D)
        old_lse = folded_lse.view(Hkv, N, G, B).permute(0, 2, 3, 1).reshape(Hkv * G, T)
        # FA2 returns +inf lse for an empty context; normalize it before the merge.
        old_lse = torch.where(old_lse == float("inf"), float("-inf"), old_lse)
        q, k, v = query[:T], key[:T], value[:T]
        new_out, new_lse = torch.empty_like(output[:T]), torch.empty((Hkv * G, T), dtype=torch.float32, device=query.device)
        ancestor_attention(q, k, v, new_out, new_lse, md.ancestors, batch=B, queries=N, scale=self.scale, causal=False)
        merge_attn_states(output[:T], old_out, old_lse, new_out, new_lse)


class EchoTreeAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return EchoTreeAttentionImpl

    @staticmethod
    def get_builder_cls():
        return EchoTreeMetadataBuilder


def register():
    """Make AttentionBackendEnum.FLASH_ATTN resolve to EchoTreeAttentionBackend (before model init)."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    from vllm.v1.attention.selector import _cached_get_attn_backend
    register_backend(AttentionBackendEnum.FLASH_ATTN, f"{__name__}.EchoTreeAttentionBackend")
    _cached_get_attn_backend.cache_clear()


def decoder_impls(vllm_config):
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention import Attention
    layers = get_layers_from_vllm_config(vllm_config, Attention)
    return [layer for layer in layers.values() if layer.impl.attn_type == AttentionType.DECODER]


def assert_installed(vllm_config):
    """Every decoder layer must run EchoTreeAttentionImpl with the split path available; returns their number."""
    decoders = decoder_impls(vllm_config)
    if not decoders or any(type(x.impl) is not EchoTreeAttentionImpl or not x.impl._split_ok for x in decoders):
        raise RuntimeError("every decoder attention layer must be an EchoTree split attention implementation")
    return len(decoders)
