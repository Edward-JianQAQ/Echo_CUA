"""The Triton kernels of EchoTree verification: ancestor attention, tree walk, KV compaction.

- ``ancestor_attention``: attention of the new query rows of a pass over the new rows only, each row seeing just
  its ancestors. It runs inside the captured FULL CUDA graph of the 16-token decode.
- ``WalkBuffers``: the greedy tree walk over the target's argmax; for T > 0 the same kernel walks one sampled
  token per node (``echotree.vllm.sampling``).
- ``compact_kv``: moves the keys and values of the accepted nodes into consecutive slots.

``WalkBuffers`` and ``compact_kv`` serve one request per pass; ``batch.py`` holds their variants for several
requests per pass. The kernels are created lazily, so that ``TRITON_INTERPRET=1`` takes effect when it is set
before the first launch (the kernels then run under the Triton interpreter, without a GPU).
"""
import triton
import triton.language as tl

from .tree import ANCESTOR_ROWS, WALK_ROWS

_KERNELS = {}


def _attention_kernel():
    """The ancestor attention kernel, created on first use.

    One program per (new token, query head). It accumulates the softmax of q . k * scale over the visible new
    rows j of the token's request, in increasing j (online softmax in float32), and stores the weighted values
    in ``O`` and the log-sum-exp of the scores in ``LSE``. Row j is visible when bit j of the token's ancestor
    word is set or, with ``CAUSAL``, when j is at most the token's own row.
    """
    if "attention" in _KERNELS:
        return _KERNELS["attention"]

    @triton.jit
    def attention(Q, K, V, ANC, O, LSE, scale,
                  q_t: tl.constexpr, q_h: tl.constexpr, k_t: tl.constexpr, k_h: tl.constexpr,
                  v_t: tl.constexpr, v_h: tl.constexpr, a_b: tl.constexpr, a_t: tl.constexpr,
                  o_t: tl.constexpr, o_h: tl.constexpr, l_h: tl.constexpr, l_t: tl.constexpr,
                  N: tl.constexpr, G: tl.constexpr, D: tl.constexpr, CAUSAL: tl.constexpr):
        token, head = tl.program_id(0), tl.program_id(1)
        batch, node = token // N, token % N
        kv_head = head // G
        d = tl.arange(0, D)
        q = tl.load(Q + token * q_t + head * q_h + d).to(tl.float32)
        bits = tl.load(ANC + batch * a_b + node * a_t)
        m, l = float("-inf"), 0.0
        acc = tl.full((D,), 0.0, tl.float32)
        # Online accumulation visits only visible ancestors, in BFS/depth order.
        # Physical sibling gaps cannot change the reduction association.
        for j in range(N):
            visible = j <= node if CAUSAL else ((bits >> j) & 1) != 0
            if visible:
                k = tl.load(K + (batch * N + j) * k_t + kv_head * k_h + d).to(tl.float32)
                v = tl.load(V + (batch * N + j) * v_t + kv_head * v_h + d).to(tl.float32)
                score = tl.sum(q * k, axis=0) * scale
                next_m = tl.maximum(m, score)
                old_weight, new_weight = tl.exp(m - next_m), tl.exp(score - next_m)
                acc = acc * old_weight + v * new_weight
                l = l * old_weight + new_weight
                m = next_m
        tl.store(O + token * o_t + head * o_h + d, acc / l)
        tl.store(LSE + head * l_h + token * l_t, m + tl.log(l))
    _KERNELS["attention"] = attention
    return attention


def ancestor_attention(q, k, v, out, lse, ancestors, *, batch, queries, scale, causal=False):
    """Fill ``out`` [T, Hq, D] and ``lse`` [Hq, T] (fp32) for the T = batch * queries new rows.

    ``q`` [T, Hq, D], ``k`` and ``v`` [T, Hkv, D], with D = 128 and Hq a multiple of Hkv. ``ancestors``: int64
    bitmask words, one row per request and one word per query (bit j set: the query sees new row j of its
    request). ``causal=True`` ignores the masks: query i sees rows 0..i. ``lse`` is the log-sum-exp of each row's
    scores, which vLLM's ``merge_attn_states`` needs to combine this result with the attention over the cached
    context.
    """
    import torch
    if not 1 <= queries <= ANCESTOR_ROWS or ancestors.dtype != torch.int64 or ancestors.ndim != 2:
        raise ValueError("ancestor attention requires N<=64 and int64 [batch,64] masks")
    if ancestors.shape[0] < batch or ancestors.shape[1] < queries:
        raise ValueError("ancestor buffer too small")
    if q.shape[0] < batch * queries or q.shape[1] % k.shape[1] or q.shape[-1] != 128:
        raise ValueError("unsupported new-token attention shape")
    if any(x.stride(-1) != 1 for x in (q, k, v, out)):
        raise ValueError("head dimension must be contiguous")
    _attention_kernel()[(batch * queries, q.shape[1])](
        q, k, v, ancestors, out, lse, scale,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        ancestors.stride(0), ancestors.stride(1), out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
        N=queries, G=q.shape[1] // k.shape[1], D=q.shape[-1], CAUSAL=causal)


def _walk_kernel():
    """The tree walk kernel, created on first use (one program).

    From the root (row 0): emit the target token of the current row, then move to the real child of the current
    row (among rows 1..VALID-1, the one with the lowest index) whose accepted token equals it; stop when there is
    none. ``OUT``: the emitted tokens (the accepted ones plus one bonus token, -1 padded); ``PATH``: the node
    path (row 0 first, -1 padded); ``COUNT``: the number of accepted nodes.
    """
    if "walk" in _KERNELS:
        return _KERNELS["walk"]

    @triton.jit
    def walk(TOP, PAR, ACC, VALID, OUT, PATH, COUNT):
        i = tl.arange(0, 16)
        tl.store(OUT + i, -1)
        tl.store(PATH + i, -1)
        tl.store(PATH, 0)
        parent = tl.load(PAR + i)
        tokens = tl.load(ACC + i)
        valid = tl.load(VALID)
        cur, accepted, emitted, running = 0, 0, 0, True
        for _ in range(16):
            if running:
                want = tl.load(TOP + cur)
                tl.store(OUT + emitted, want)
                emitted += 1
                match = (i > 0) & (i < valid) & (parent == cur) & (tokens == want)
                child = tl.min(tl.where(match, i, 16), axis=0)
                if child < 16:
                    accepted += 1
                    tl.store(PATH + accepted, child)
                    cur = child
                else:
                    running = False
        tl.store(COUNT, accepted)
    _KERNELS["walk"] = walk
    return walk


class WalkBuffers:
    """Persistent device buffers of the walk; ``output`` is what the sampler hook returns."""

    def __init__(self, device):
        import torch
        self.parents = torch.full((16,), -1, dtype=torch.int32, device=device)
        self.acc_tokens = torch.full((16,), -1, dtype=torch.int32, device=device)
        self.n_valid = torch.ones((1,), dtype=torch.int32, device=device)
        self.output = torch.full((1, 16), -1, dtype=torch.int32, device=device)
        self.path = torch.full((16,), -1, dtype=torch.int32, device=device)
        self.accepted = torch.zeros((1,), dtype=torch.int32, device=device)

    def stage(self, spec):
        """Stage one tree of at most 16 rows: its parents, its accepted tokens and its number of real rows."""
        import torch
        n = len(spec.tok)
        if not 1 <= n <= WALK_ROWS:
            raise ValueError("the GPU walk supports at most 16 query rows")
        self.parents.fill_(-1)
        self.acc_tokens.fill_(-1)
        self.parents[:n].copy_(torch.tensor(spec.parent, dtype=torch.int32, device=self.parents.device))
        self.acc_tokens[:n].copy_(torch.tensor(spec.acc_tok, dtype=torch.int32, device=self.acc_tokens.device))
        self.n_valid.fill_(spec.n_valid)

    def sample(self, logits):
        """Greedy walk on raw logits; returns [1, 16] int32 = accepted tokens + bonus, -1 padded."""
        import torch
        if logits.ndim != 2 or not 1 <= logits.shape[0] <= WALK_ROWS:
            raise ValueError("one logits row per scheduled tree query is required")
        top1 = torch.argmax(logits, dim=-1).to(torch.int32)
        return self.walk(top1)

    def walk(self, targets):
        """The walk on per-node target tokens: the argmax (``sample``), or one draw per node for T > 0
        (``echotree.vllm.sampling.node_targets``)."""
        import torch
        if targets.ndim != 1 or not 1 <= targets.shape[0] <= WALK_ROWS or targets.dtype != torch.int32:
            raise ValueError("one int32 target token per scheduled tree query is required")
        _walk_kernel()[(1,)](targets, self.parents, self.acc_tokens, self.n_valid, self.output, self.path,
                             self.accepted)
        return self.output


def _compact_kernel():
    """The KV compaction kernel, created on first use.

    One program per (key or value, head and chunk of the head dimension): for k = 1..COUNT in increasing order it
    copies the entry at slot ``SLOTS[PATH[k]]`` to slot ``SLOTS[k]``.
    """
    if "compact" in _KERNELS:
        return _KERNELS["compact"]

    @triton.jit
    def compact(CACHE, SLOTS, PATH, COUNT,
                s_kv: tl.constexpr, s_b: tl.constexpr, s_t: tl.constexpr,
                s_h: tl.constexpr, s_d: tl.constexpr, BLOCK: tl.constexpr,
                HEADS: tl.constexpr, DIM: tl.constexpr, CHUNK: tl.constexpr):
        kv, hc = tl.program_id(0), tl.program_id(1)
        chunks = tl.cdiv(DIM, CHUNK)
        head, chunk = hc // chunks, hc % chunks
        d = chunk * CHUNK + tl.arange(0, CHUNK)
        mask = d < DIM
        accepted = tl.load(COUNT)
        for k in range(1, 16):
            if k <= accepted:
                node = tl.load(PATH + k)
                src, dst = tl.load(SLOTS + node), tl.load(SLOTS + k)
                if src != dst:
                    source = CACHE + kv * s_kv + (src // BLOCK) * s_b + (src % BLOCK) * s_t + head * s_h + d * s_d
                    target = CACHE + kv * s_kv + (dst // BLOCK) * s_b + (dst % BLOCK) * s_t + head * s_h + d * s_d
                    value = tl.load(source, mask=mask, other=0)
                    tl.store(target, value, mask=mask)
    _KERNELS["compact"] = compact
    return compact


def compact_kv(cache, slot_mapping, path, accepted, *, chunk=128, device_type="cuda"):
    """Copy K/V of ``slot[path[k]]`` to ``slot[k]`` for k = 1..accepted (one decoder layer).

    ``cache``: [2, blocks, block_size, heads, dim] in bf16, fp16 or fp32; ``slot_mapping``: int64, the slots of
    the pass's rows first; ``path``: int32 [16]; ``accepted``: int32 [1]. ``device_type`` lets the kernel run on
    a CPU cache under the Triton interpreter; the runner always uses the default.
    """
    import torch
    if cache.ndim != 5 or cache.shape[0] != 2 or cache.device.type != device_type:
        raise ValueError("GPU compaction requires a decoder cache [2,blocks,block_size,heads,dim]")
    if cache.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("quantized cache compaction is unsupported")
    if slot_mapping.dtype != torch.int64 or path.dtype != torch.int32 or accepted.dtype != torch.int32:
        raise ValueError("invalid slot/path/count ABI")
    if slot_mapping.numel() < 16 or path.numel() != 16 or accepted.numel() != 1:
        raise ValueError("persistent slot/path buffers must cover the 16-query contract")
    _compact_kernel()[(2, cache.shape[3] * triton.cdiv(cache.shape[4], chunk))](
        cache, slot_mapping, path, accepted, *cache.stride(),
        BLOCK=cache.shape[2], HEADS=cache.shape[3], DIM=cache.shape[4], CHUNK=chunk)
