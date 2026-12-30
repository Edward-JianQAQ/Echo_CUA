"""CPU-side tree bookkeeping of one verification pass (no torch, no vLLM).

Everything the runner and the attention builder derive from a drafter ``TreeSpec`` before the GPU sees it, as
pure functions that run on a CPU:

- ``scheduled_prefix``: the part of an offered tree that vLLM actually scheduled;
- ``position_offsets``: the correction added to vLLM's sequential positions, so that node i keeps KV slot
  ``ctx + i`` but gets the rotary position ``ctx + depth[i]``; ``check_mrope_decode_rows``: the check under
  which the same correction applies to M-RoPE position rows;
- ``chain_ancestors`` / ``tree_ancestors``: the int64 ancestor-bitmask rows read by the ancestor attention
  kernel;
- ``check_tree_rows``: the validation of a staged parent array;
- ``shape_eligible``: which batches take the split-KV attention path;
- ``sampling_supported``: which requests may bypass vLLM's sampler with the greedy walk;
  ``sampled_walk_supported`` / ``sampling_mode``: the same for the sampled walk of T > 0 requests (opt-in);
- ``force_uniform_decode``: the prefill dispatch guard;
- ``walk_reference`` / ``validate_path`` / ``compact_reference``: CPU references of the GPU walk and of the KV
  compaction.
"""
from ..drafter.tree import TreeSpec

ANCESTOR_ROWS = 64   # ancestor-mask words per request (one int64 per query row) = the largest split query count
WALK_ROWS = 16       # rows of the GPU walk / KV compaction: the root + 15 draft nodes


def signed_word(word):
    """Unsigned 64-bit mask -> the int64 value stored in the torch buffer."""
    return word - (1 << 64) if word >= (1 << 63) else word


def chain_ancestors(queries):
    """Causal rows: query i sees nodes 0..i (used for chains, plain decodes and graph capture)."""
    return tuple(signed_word((1 << (i + 1)) - 1) for i in range(queries))


def tree_ancestors(parents):
    """Tree rows: node i sees its ancestors and itself (``bits[parent] | 1 << i``)."""
    bits = []
    for i, parent in enumerate(parents):
        bits.append(1 if i == 0 else bits[parent] | (1 << i))
    return tuple(signed_word(b) for b in bits)


def position_offsets(depth):
    """Per-row delta added in place to vLLM's positions: ``depth[i] - i``."""
    return tuple(int(d) - i for i, d in enumerate(depth))


def check_mrope_decode_rows(rows):
    """M-RoPE positions of a tree pass (``[3, n]``) must be three equal runs of consecutive positions.

    vLLM 0.19 gives every completion token ``mrope_position_delta + context + i`` in all three rows
    (``MRotaryEmbedding.get_next_input_positions_tensor``), so a tree pass (decode tokens only) is ``p0 + i`` in
    every row, and adding ``depth[i] - i`` to each row gives node i the position ``p0 + depth[i]``, as a chain
    token at that depth. Anything else (prompt or image positions in the pass) is refused. Returns ``p0``.
    """
    rows = [[int(x) for x in row] for row in rows]
    if len(rows) != 3 or not rows[0] or any(row != rows[0] for row in rows[1:]):
        raise RuntimeError("M-RoPE tree pass needs three equal decode position rows")
    if rows[0] != list(range(rows[0][0], rows[0][0] + len(rows[0]))):
        raise RuntimeError("M-RoPE tree pass needs consecutive decode positions")
    return rows[0][0]


def scheduled_prefix(spec, input_tokens, scheduled_drafts):
    """The scheduled part of an offered tree, or None (then the pass runs as a plain chain).

    vLLM schedules ``spec.tok[1:]`` as draft tokens; it may trim them (context or token budget). A BFS prefix of
    a tree is still a tree, so the first n rows are kept with ``n_valid = min(n_valid, n)``. Fewer than 2 rows,
    more than ``WALK_ROWS`` rows, or tokens that differ from the offer, mean the offer was not scheduled as made.
    """
    n = len(input_tokens)
    if n < 2 or n > len(spec.tok) or n > WALK_ROWS:
        return None
    if tuple(input_tokens) != spec.tok[:n] or tuple(scheduled_drafts) != spec.tok[1:n]:
        return None
    return TreeSpec(spec.tok[:n], spec.parent[:n], spec.depth[:n], spec.acc_tok[:n],
                    spec.anc[:n], min(spec.n_valid, n))


def check_tree_rows(parents, n_valid):
    """Validate a staged parent array (root first, parents precede children, BFS by depth)."""
    parents = tuple(parents)
    if not 1 <= len(parents) <= ANCESTOR_ROWS or parents[0] != -1:
        raise ValueError("invalid tree root or size")
    if type(n_valid) is not int or not 1 <= n_valid <= len(parents):
        raise ValueError("invalid real-node prefix")
    depth = [0]
    for i, p in enumerate(parents[1:], 1):
        if type(p) is not int or not 0 <= p < i:
            raise ValueError("tree parents must precede children")
        depth.append(depth[p] + 1)
    if depth[:n_valid] != sorted(depth[:n_valid]):
        raise ValueError("tree nodes must be ordered by depth")
    return parents


def shape_eligible(batch, tokens, queries, *, speculative, causal=True, cascade=False,
                   dcp_world_size=1, batch_invariant=False, prefilling=False):
    """True for uniform speculative batches (B requests x N queries, 2 <= N <= 64) with causal attention, no
    cascade attention, a single decode-context-parallel rank, batch invariance off and no request prefilling."""
    return bool(speculative and batch > 0 and 2 <= queries <= ANCESTOR_ROWS and tokens == batch * queries
                and causal and not cascade and dcp_world_size == 1 and not batch_invariant and not prefilling)


BUILTIN_PROCESSORS = "vllm.v1.sample.logits_processor.builtin"


def _builtin_processors_inactive(metadata):
    """vLLM installs its built-in logits processors even when they are inactive; an active one,
    or any custom processor, must not be bypassed by the walk."""
    for processor in metadata.logitsprocs.non_argmax_invariant:
        cls = type(processor)
        if cls.__module__ != BUILTIN_PROCESSORS:
            return False
        if cls.__name__ == "MinTokensLogitsProcessor" and not processor.min_toks:
            continue
        if cls.__name__ == "LogitBiasLogitsProcessor" and not processor.biases:
            continue
        if cls.__name__ == "ThinkingTokenBudgetLogitsProcessor" and not processor.is_enabled:
            continue
        return False
    return True


def sampling_supported(metadata, params):
    """True if the argmax walk gives exactly what vLLM's sampler would (plain greedy)."""
    if not _builtin_processors_inactive(metadata):
        return False
    return (metadata.all_greedy and metadata.max_num_logprobs is None and metadata.no_penalties
            and metadata.allowed_token_ids_mask is None and not metadata.bad_words_token_ids
            and params.temperature == 0 and params.logprobs is None and params.prompt_logprobs is None
            and params.min_tokens == 0 and not params.stop and not params.logit_bias
            and not getattr(params, "structured_outputs", None))


def sampled_walk_supported(metadata, params):
    """True if the sampled walk (``echotree.vllm.sampling``) draws exactly as vLLM's sampler would (T > 0).

    Plain random sampling: vLLM's ``all_random`` with temperature >= its epsilon, and only top-k / top-p / a seed.
    The same inactive built-in processors as the greedy check are allowed; of the argmax-invariant ones only vLLM's
    min-p processor, with min_p = 0. Opt-in (``echotree.drafter.request.sampled_verification``): without it every
    T > 0 request keeps vLLM's sampler.
    """
    from ..drafter.request import SAMPLING_EPS, sampled_verification
    if not (sampled_verification() and getattr(metadata, "all_random", False)):
        return False
    if not _builtin_processors_inactive(metadata):
        return False
    for processor in getattr(metadata.logitsprocs, "argmax_invariant", ()):
        cls = type(processor)
        if cls.__module__ != BUILTIN_PROCESSORS or cls.__name__ != "MinPLogitsProcessor":
            return False
    return (metadata.max_num_logprobs is None and metadata.no_penalties
            and metadata.allowed_token_ids_mask is None and not metadata.bad_words_token_ids
            and params.temperature >= SAMPLING_EPS and not getattr(params, "min_p", 0)
            and params.logprobs is None and params.prompt_logprobs is None
            and params.min_tokens == 0 and not params.stop and not params.logit_bias
            and not getattr(params, "structured_outputs", None))


def sampling_mode(metadata, params):
    """How a staged tree is verified: "greedy" (argmax walk), "sampled" (one draw per node) or None (refuse)."""
    if sampling_supported(metadata, params):
        return "greedy"
    if sampled_walk_supported(metadata, params):
        return "sampled"
    return None


def force_uniform_decode(forced, num_computed_tokens, num_prompt_tokens):
    """Prefill dispatch guard: the ``force_uniform_decode`` value passed on to vLLM.

    vLLM 0.19 classifies a batch as a uniform decode from its query shape alone, so a 16-token prefill chunk
    (e.g. after a prefix-cache hit) would run on the FULL graph captured for the split tree decode. While any
    request is still prefilling, the batch is forced to the non-uniform (PIECEWISE, eager attention) route. An
    explicit value (graph capture, dummy runs) is kept.
    """
    if forced is None and any(int(c) < int(p) for c, p in zip(num_computed_tokens, num_prompt_tokens)):
        return False
    return forced


def walk_reference(top1, parents, acc_tokens, n_valid):
    """CPU reference of the GPU walk: emitted tokens (accepted path + bonus) and node path."""
    if not 1 <= n_valid <= len(parents) <= WALK_ROWS or len(top1) != len(parents) or len(acc_tokens) != len(parents):
        raise ValueError("invalid tree walk shape")
    cur, emitted, path = 0, [], [0]
    for _ in range(WALK_ROWS):
        want = int(top1[cur])
        if want < 0:
            raise ValueError("top1 ids must be nonnegative")
        emitted.append(want)
        child = next((i for i in range(1, n_valid) if parents[i] == cur and acc_tokens[i] == want), None)
        if child is None:
            return tuple(emitted), tuple(path)
        path.append(child)
        cur = child
    raise AssertionError("tree walk did not terminate")


def validate_path(path):
    """An accepted BFS path increases and never copies from a slot below its destination."""
    path = tuple(int(x) for x in path)
    if not path or path[0] != 0 or len(path) > WALK_ROWS:
        raise ValueError("path must include root and at most 15 accepted nodes")
    if any(p < k or (k and p <= path[k - 1]) for k, p in enumerate(path)):
        raise ValueError("accepted BFS path must increase and preserve source>=destination")
    return path


def compact_reference(cache, slot_mapping, path):
    """CPU reference of the KV compaction on a [2, blocks, block_size, heads, dim] cache.

    For k = 1..accepted in order, slot ``ctx+k`` takes the K/V of slot ``ctx+path[k]``.
    BFS order guarantees ``path[k] >= k``, so increasing k never reads an overwritten slot.
    """
    if cache.ndim != 5 or cache.shape[0] != 2:
        raise ValueError("cache must be [2, blocks, block_size, heads, dim]")
    path = validate_path(path)
    slots = [int(x) for x in slot_mapping]
    block = cache.shape[2]
    for k in range(1, len(path)):
        src, dst = slots[path[k]], slots[k]
        if min(src, dst) < 0:
            raise ValueError("a committed path cannot use a padded slot")
        if src != dst:
            cache[:, dst // block, dst % block] = cache[:, src // block, src % block].clone()
