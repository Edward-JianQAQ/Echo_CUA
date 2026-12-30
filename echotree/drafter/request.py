"""Per-call request facts the drafter needs, and the boundary of the committed response.

``CallParams.from_sampling_params`` turns a vLLM ``SamplingParams`` (or any object with the same attributes) into
these facts; ``bounded_reply`` cuts an output at its stop token or at its length limit.
"""
import os
from dataclasses import dataclass

# Sampling features under which drafting is switched off for the whole request.
_UNSUPPORTED_FIELDS = ("bad_words", "_bad_words_token_ids", "allowed_token_ids", "logit_bias",
                       "structured_outputs", "logits_processors", "stop")
SAMPLING_EPS = 1e-5    # vLLM's _SAMPLING_EPS: 0 < T < eps decodes greedily in vLLM but is not plain T = 0
SAMPLED_VERIFICATION_ENV = "ECHOTREE_SAMPLED_VERIFICATION"


def sampled_verification():
    """True if T > 0 requests draft and are verified by the sampled walk (``ECHOTREE_SAMPLED_VERIFICATION=1``).

    Off by default: a request with T != 0 then runs vLLM's own decoding without drafts.
    """
    return os.environ.get(SAMPLED_VERIFICATION_ENV) == "1"


def unsupported(params):
    """True if the request needs anything but plain decoding.

    Plain decoding is greedy (T = 0), or, with ``sampled_verification()``, a temperature >= vLLM's epsilon with
    top-k / top-p / a seed only. min_tokens, ignore_eos, min_p, a presence / frequency / repetition penalty and
    every feature in ``_UNSUPPORTED_FIELDS`` switch drafting off.
    """
    t = getattr(params, "temperature", 0)
    return ((t != 0 and (t < SAMPLING_EPS or not sampled_verification())) or getattr(params, "min_tokens", 0) > 0
            or getattr(params, "ignore_eos", False) or getattr(params, "min_p", 0) > 0
            or getattr(params, "presence_penalty", 0) != 0 or getattr(params, "frequency_penalty", 0) != 0
            or getattr(params, "repetition_penalty", 1) != 1
            or any(getattr(params, name, None) for name in _UNSUPPORTED_FIELDS))


@dataclass(frozen=True)
class CallParams:
    """What the drafter needs to know about one request.

    max_tokens   output cap (None = only the context limit).
    stop_ids     token IDs that end the response (the request's stop ids, plus the model's EOS ids and vLLM's
                 all_stop_token_ids unless ignore_eos), e.g. {151644}.
    min_tokens   a stop token before this many tokens does not end the response.
    draftable    False if the request needs anything but plain decoding (see ``unsupported``).
    logprobs     (prompt_)logprobs requested: no tree is drafted, chain drafts only.
    string_stop  stop strings set: the end of the response cannot be reconstructed from token IDs, so the call
                 never drafts and its response never joins the intra-task history.
    """
    max_tokens: int | None
    stop_ids: frozenset = frozenset()
    min_tokens: int = 0
    draftable: bool = True
    logprobs: bool = False
    string_stop: bool = False

    def __post_init__(self):
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError("max_tokens must be None or a positive integer")
        object.__setattr__(self, "stop_ids", frozenset(int(t) for t in self.stop_ids))

    @classmethod
    def from_sampling_params(cls, params, model_eos_ids=()):
        """From a vLLM ``SamplingParams`` (or an object with the same attributes) and the model's EOS ids."""
        stop = set(getattr(params, "stop_token_ids", ()) or ())
        if not getattr(params, "ignore_eos", False):
            stop.update(model_eos_ids)
            stop.update(getattr(params, "all_stop_token_ids", ()) or ())
        return cls(max_tokens=getattr(params, "max_tokens", None), stop_ids=frozenset(stop),
                   min_tokens=getattr(params, "min_tokens", 0) or 0,
                   draftable=not unsupported(params),
                   logprobs=(getattr(params, "logprobs", None) is not None
                             or getattr(params, "prompt_logprobs", None) is not None),
                   string_stop=bool(getattr(params, "stop", None)))


def bounded_reply(output_tokens, params):
    """Committed response and its terminal reason ("stop", "length" or None).

    The response ends at (and includes) the first stop token at index >= min_tokens - 1, or is cut at
    max_tokens. Tokens the verifier emitted past that boundary are dropped. A reason of None means that the
    response has not ended (or, with stop strings, that its end cannot be known from token IDs).
    """
    ids = tuple(int(t) for t in output_tokens)
    if any(t < 0 for t in ids):
        raise ValueError("output contains placeholder/negative token IDs")
    if params.string_stop:
        return ids, None
    cap = params.max_tokens
    prefix = ids if cap is None else ids[:cap]
    for i, token in enumerate(prefix):
        if token in params.stop_ids and i + 1 >= params.min_tokens:
            return prefix[:i + 1], "stop"
    if cap is not None and len(ids) >= cap:
        return prefix, "length"
    return prefix, None
