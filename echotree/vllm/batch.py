"""Tree verification for several requests per pass (an engine with ``max_num_seqs > 1``).

With ``max_num_seqs = 1``, ``batch_mode`` is False and nothing in this module runs.

The decoding requests of a step are verified together, as one B x N batch of query tokens. The proposer pads
every draft to the full 15 tokens (``pad_tree`` / ``pad_chain``): a padded tree node never matches
(``acc_tok = -1``), a padded chain token is an ordinary token that is accepted only if it is the target's argmax,
so padding never changes an emitted token. Every request is walked on the GPU: a tree as offered, a chain as a
one-path tree whose every node is valid (``chain_spec``), which is exactly vLLM's greedy rejection sampler.
``predict_mixed`` and ``main_path`` serve the steps in which a request is still reading its prompt.

Kernels (``kernels.py`` holds the ones for one request per pass):

- ``BatchWalkBuffers.walk``: the greedy walk of ``kernels.WalkBuffers`` with one program per request.
- ``compact_kv_batch``: the KV compaction of ``kernels.compact_kv`` with one grid axis per request; request b
  reads its slots at ``b * N``.

CPU references: ``walk_reference_batch`` and ``compact_reference_batch`` (they apply ``tree.walk_reference`` /
``tree.compact_reference`` row by row).
"""
import triton
import triton.language as tl

from ..drafter.tree import TreeSpec
from .tree import WALK_ROWS, compact_reference, walk_reference

NUM_DRAFT_TOKENS = WALK_ROWS - 1        # 15 draft tokens + the root = the 16 queries of a verification pass


def batch_mode(vllm_config):
    """True for an engine with ``max_num_seqs > 1``: several requests can share a verification pass."""
    return int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 1) or 1) > 1


# ---- draft padding (lossless) ---------------------------------------------------------------------
def pad_tree(spec, rows=WALK_ROWS, dummy_token=0):
    """``spec`` with dummy children of the root appended up to ``rows`` rows (they never match)."""
    n = len(spec.tok)
    if n > rows:
        raise ValueError("tree is larger than the padded size")
    if n == rows:
        return spec
    tok, par, dep, acc, anc = list(spec.tok), list(spec.parent), list(spec.depth), list(spec.acc_tok), list(spec.anc)
    for i in range(n, rows):
        tok.append(int(dummy_token))
        par.append(0)
        dep.append(1)
        acc.append(-1)
        anc.append(1 | (1 << i))
    return TreeSpec(tuple(tok), tuple(par), tuple(dep), tuple(acc), tuple(anc), spec.n_valid)


def pad_chain(tokens, k=NUM_DRAFT_TOKENS, dummy_token=0):
    """A chain draft extended with ``dummy_token`` to ``k`` tokens (accepted only where it is the argmax)."""
    tokens = [int(t) for t in tokens]
    if len(tokens) > k:
        raise ValueError("chain is longer than the padded size")
    return tokens + [int(dummy_token)] * (k - len(tokens))


def main_path(spec):
    """Tokens (root excluded) of the tree's main path: from the root, always the first child in BFS order (the earliest
    selected child among a node's siblings, i.e. the drafter's highest priority), down to a leaf."""
    tokens, node = [], 0
    while True:
        child = next((i for i in range(1, spec.n_valid) if spec.parent[i] == node), None)
        if child is None:
            return tokens
        tokens.append(int(spec.tok[child]))
        node = child


def predict_mixed(sampled_token_ids, ended):
    """Is the next step expected to carry a prefill chunk? Yes if a request of this step is still prefilling (no
    sampled tokens) or a request's response ended in this step (a new request can then join and prefill).
    ``ended``: one flag per request with sampled tokens."""
    return any(not s for s in sampled_token_ids) or any(ended)


def chain_spec(tokens):
    """The scheduled tokens of a chain row (root first) as a one-path TreeSpec with every node valid."""
    tokens = tuple(int(t) for t in tokens)
    n = len(tokens)
    if not 1 <= n <= WALK_ROWS:
        raise ValueError("a chain row has 1..16 scheduled tokens")
    anc, bits = [], 0
    for i in range(n):
        bits |= 1 << i
        anc.append(bits)
    return TreeSpec(tokens, tuple(range(-1, n - 1)), tuple(range(n)), tokens, tuple(anc), n)


# ---- CPU references -------------------------------------------------------------------------------
def walk_reference_batch(top1, specs):
    """Per request: (emitted tokens, node path) of the greedy walk; ``top1`` rows are the requests' N targets."""
    out = []
    for row, spec in zip(top1, specs):
        row = [int(x) for x in row][:len(spec.tok)]
        out.append(walk_reference(row, spec.parent, spec.acc_tok, spec.n_valid))
    return out


def compact_reference_batch(cache, slot_mapping, paths, queries):
    """``tree.compact_reference`` per request b on the slots ``slot_mapping[b * queries:(b + 1) * queries]``
    (in place, like the reference it applies)."""
    slots = [int(x) for x in slot_mapping]
    for b, path in enumerate(paths):
        compact_reference(cache, slots[b * queries:(b + 1) * queries], path)
    return cache


# ---- kernels --------------------------------------------------------------------------------------
_KERNELS = {}


def _walk_kernel():
    """The batched walk kernel, created on first use: program b walks the 16-wide row of request b and reads its
    N targets at ``TOP + b * N``."""
    if "walk" in _KERNELS:
        return _KERNELS["walk"]

    @triton.jit
    def walk(TOP, PAR, ACC, VALID, OUT, PATH, COUNT, N: tl.constexpr):
        b = tl.program_id(0)
        i = tl.arange(0, 16)
        out, path, top = OUT + b * 16, PATH + b * 16, TOP + b * N
        tl.store(out + i, -1)
        tl.store(path + i, -1)
        tl.store(path, 0)
        parent = tl.load(PAR + b * 16 + i)
        tokens = tl.load(ACC + b * 16 + i)
        valid = tl.load(VALID + b)
        cur, accepted, emitted, running = 0, 0, 0, True
        for _ in range(16):
            if running:
                want = tl.load(top + cur)
                tl.store(out + emitted, want)
                emitted += 1
                match = (i > 0) & (i < valid) & (parent == cur) & (tokens == want)
                child = tl.min(tl.where(match, i, 16), axis=0)
                if child < 16:
                    accepted += 1
                    tl.store(path + accepted, child)
                    cur = child
                else:
                    running = False
        tl.store(COUNT + b, accepted)
    _KERNELS["walk"] = walk
    return walk


def _compact_kernel():
    """The batched KV compaction kernel, created on first use: the third grid axis is the request, whose slots
    start at ``SLOTS + b * N`` and whose path starts at ``PATH + b * 16``."""
    if "compact" in _KERNELS:
        return _KERNELS["compact"]

    @triton.jit
    def compact(CACHE, SLOTS, PATH, COUNT,
                s_kv: tl.constexpr, s_b: tl.constexpr, s_t: tl.constexpr,
                s_h: tl.constexpr, s_d: tl.constexpr, BLOCK: tl.constexpr,
                HEADS: tl.constexpr, DIM: tl.constexpr, CHUNK: tl.constexpr, N: tl.constexpr):
        kv, hc, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        chunks = tl.cdiv(DIM, CHUNK)
        head, chunk = hc // chunks, hc % chunks
        d = chunk * CHUNK + tl.arange(0, CHUNK)
        mask = d < DIM
        accepted = tl.load(COUNT + b)
        slots, path = SLOTS + b * N, PATH + b * 16
        for k in range(1, 16):
            if k <= accepted:
                node = tl.load(path + k)
                src, dst = tl.load(slots + node), tl.load(slots + k)
                if src != dst:
                    source = CACHE + kv * s_kv + (src // BLOCK) * s_b + (src % BLOCK) * s_t + head * s_h + d * s_d
                    target = CACHE + kv * s_kv + (dst // BLOCK) * s_b + (dst % BLOCK) * s_t + head * s_h + d * s_d
                    value = tl.load(source, mask=mask, other=0)
                    tl.store(target, value, mask=mask)
    _KERNELS["compact"] = compact
    return compact


class BatchWalkBuffers:
    """Persistent device buffers of the batched walk: one 16-wide row per request (capacity rows)."""

    def __init__(self, device, capacity):
        import torch
        if type(capacity) is not int or capacity < 1:
            raise ValueError("positive walk capacity required")
        self.capacity = capacity
        self.parents = torch.full((capacity, 16), -1, dtype=torch.int32, device=device)
        self.acc_tokens = torch.full((capacity, 16), -1, dtype=torch.int32, device=device)
        self.n_valid = torch.ones((capacity,), dtype=torch.int32, device=device)
        self.output = torch.full((capacity, 16), -1, dtype=torch.int32, device=device)
        self.path = torch.full((capacity, 16), -1, dtype=torch.int32, device=device)
        self.accepted = torch.zeros((capacity,), dtype=torch.int32, device=device)
        self.rows = 0
        self.queries = 0

    def stage(self, specs):
        """Stage one spec per request (all with the same number of rows N <= 16)."""
        import torch
        B = len(specs)
        if not 1 <= B <= self.capacity:
            raise ValueError("batch exceeds the walk capacity")
        N = len(specs[0].tok)
        if not 2 <= N <= WALK_ROWS or any(len(s.tok) != N for s in specs):
            raise ValueError("a batched walk needs one uniform query count 2..16")
        parents = torch.full((B, 16), -1, dtype=torch.int32)
        acc = torch.full((B, 16), -1, dtype=torch.int32)
        for b, spec in enumerate(specs):
            parents[b, :N] = torch.tensor(spec.parent, dtype=torch.int32)
            acc[b, :N] = torch.tensor(spec.acc_tok, dtype=torch.int32)
        valid = torch.tensor([s.n_valid for s in specs], dtype=torch.int32)
        self.parents[:B].copy_(parents)
        self.acc_tokens[:B].copy_(acc)
        self.n_valid[:B].copy_(valid)
        self.rows, self.queries = B, N

    def sample(self, logits):
        """Greedy walk on raw logits [B * N, vocab]; returns [B, 16] int32 = accepted tokens + bonus, -1 padded."""
        import torch
        B, N = self.rows, self.queries
        if logits.ndim != 2 or logits.shape[0] != B * N:
            raise ValueError("one logits row per scheduled query of the staged batch is required")
        return self.walk(torch.argmax(logits, dim=-1).to(torch.int32))

    def walk(self, targets):
        """The walk on int32 targets [B * N], the N of each staged request in turn; returns ``output[:B]``."""
        import torch
        B, N = self.rows, self.queries
        if targets.ndim != 1 or targets.shape[0] != B * N or targets.dtype != torch.int32:
            raise ValueError("one int32 target per scheduled query of the staged batch is required")
        _walk_kernel()[(B,)](targets, self.parents, self.acc_tokens, self.n_valid, self.output, self.path,
                             self.accepted, N=N)
        return self.output[:B]


def compact_kv_batch(cache, slot_mapping, path, accepted, *, queries, chunk=128, device_type="cuda"):
    """``kernels.compact_kv`` for B requests at once (one decoder layer): request b's slots are
    ``slot_mapping[b * queries:(b + 1) * queries]``, its path ``path[b]`` and count ``accepted[b]``."""
    import torch
    if cache.ndim != 5 or cache.shape[0] != 2 or cache.device.type != device_type:
        raise ValueError("GPU compaction requires a decoder cache [2,blocks,block_size,heads,dim]")
    if cache.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("quantized cache compaction is unsupported")
    if slot_mapping.dtype != torch.int64 or path.dtype != torch.int32 or accepted.dtype != torch.int32:
        raise ValueError("invalid slot/path/count ABI")
    B = accepted.numel()
    if path.ndim != 2 or path.shape != (B, 16) or not 2 <= queries <= WALK_ROWS or slot_mapping.numel() < B * queries:
        raise ValueError("per-request paths [B,16] and B * queries slots are required")
    _compact_kernel()[(2, cache.shape[3] * triton.cdiv(cache.shape[4], chunk), B)](
        cache, slot_mapping, path, accepted, *cache.stride(),
        BLOCK=cache.shape[2], HEADS=cache.shape[3], DIM=cache.shape[4], CHUNK=chunk, N=queries)
