"""The sampled tree walk (T > 0): one target token per tree node, drawn as vLLM's sampler draws it.

For a draft tree fixed before the noise is drawn, emitting at each visited node a token drawn from the target's
processed distribution p(. | path) and descending while it equals a child is speculative sampling with one-hot
drafts: on a chain it is vLLM 0.19's rejection sampler without draft probabilities (``rejection_sampler.py``,
NO_DRAFT_PROBS: accept x when p(x) >= u, else draw from p without x), and a tree applies the same rule along the
path that is taken. Every emitted token is a draw from the target's conditional given the tokens emitted before
it, so the output follows the target's distribution.

Exactness needs two things:

1. each node's distribution is processed as vLLM 0.19's ``Sampler`` processes the request's row: float32 logits,
   division by the request's temperature, ``apply_top_k_top_p_pytorch`` (the path vLLM takes for fewer than 8
   rows, hence for the single row of a request that decodes without drafts), float32 softmax;
2. every node draws its own noise: q ~ Exp(1) i.i.d. per row and token, token = argmax(p / q) (vLLM's
   ``random_sample``), from the request's generator when the request is seeded. One noise row shared by the nodes
   would correlate consecutive tokens.

The walk kernel is the one of the greedy walk: ``WalkBuffers.walk`` receives these per-node targets instead of
the argmax.
"""


def node_probs(logits, *, temperature, top_k=None, top_p=None):
    """[n, V] float32 probabilities of each row as vLLM's sampler would sample it (does not modify ``logits``).

    temperature, top_k, top_p: the request's values (python numbers or one-element tensors, as in vLLM's
    ``SamplingMetadata``); top_k / top_p None = off.
    """
    import torch
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
    n = logits.shape[0]
    x = logits.to(torch.float32, copy=True)

    def rows(value, dtype):
        """One request's value as a contiguous [n] tensor on the device of the logits."""
        value = torch.as_tensor(value, dtype=dtype, device=x.device).reshape(-1)
        if value.numel() != 1:
            raise ValueError("one request's sampling values expected")
        return value.expand(n).contiguous()

    x.div_(rows(temperature, torch.float32).unsqueeze(dim=1))
    k = None if top_k is None else rows(top_k, torch.int64)
    p = None if top_p is None else rows(top_p, torch.float32)
    x = apply_top_k_top_p_pytorch(x, k, p)
    return x.softmax(dim=-1, dtype=torch.float32)


def node_targets(logits, *, temperature, top_k=None, top_p=None, generator=None):
    """[n] int32: one independent draw per row of ``logits`` [n, V] (the walk's per-node targets)."""
    import torch
    probs = node_probs(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    q = torch.empty_like(probs)
    q.exponential_(generator=generator)
    return probs.div_(q).argmax(dim=-1).to(torch.int32)


def request_sampling(metadata, index=0):
    """The ``node_targets`` keyword arguments of request ``index`` in vLLM's ``SamplingMetadata``."""
    pick = (lambda t: None if t is None else t[index:index + 1])
    return dict(temperature=pick(metadata.temperature), top_k=pick(metadata.top_k), top_p=pick(metadata.top_p),
                generator=metadata.generators.get(index))
