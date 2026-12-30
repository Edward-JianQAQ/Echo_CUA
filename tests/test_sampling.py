"""Sampled verification (T > 0): the tree walk on one sampled target token per node, on the CPU.

* which requests take the sampled walk: only with ``ECHOTREE_SAMPLED_VERIFICATION=1``, and only plain
  temperature / top-k / top-p sampling;
* ``node_probs`` processes the logits of every node as vLLM's sampler processes the row of a request;
* the walk on ``node_targets`` emits token sequences with the target model's distribution: a chi-square
  goodness-of-fit test against the exact distribution, which is computed in float64 from the definitions of
  temperature, top-k and top-p, for a tree, a chain and a padded tree;
* the same test rejects a walk whose nodes share one draw of noise;
* the walk kernel on sampled targets, and the runner hooks for a sampling request.
"""
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ["TRITON_INTERPRET"] = "1"            # run the Triton kernels on the CPU
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import CallParams, TreeSpec  # noqa: E402
from echotree.drafter.request import SAMPLED_VERIFICATION_ENV, unsupported  # noqa: E402
from echotree.vllm import tree as ops  # noqa: E402
from echotree.vllm.attention import TREE_STAGE  # noqa: E402
from echotree.vllm.kernels import WalkBuffers  # noqa: E402
from echotree.vllm.sampling import node_probs, node_targets, request_sampling  # noqa: E402

PASSES = 100_000


def opted_in(on=True):
    return fakes.environment(**{SAMPLED_VERIFICATION_ENV: "1" if on else None})


def sampling_request(**overrides):
    """The ``SamplingParams`` fields of a request that samples with temperature 0.7 and top-p 0.9."""
    values = dict(temperature=0.7, top_p=0.9, top_k=0, min_p=0.0, seed=None, logprobs=None, prompt_logprobs=None,
                  min_tokens=0, stop=[], logit_bias=None, structured_outputs=None, presence_penalty=0.0,
                  frequency_penalty=0.0, repetition_penalty=1.0, ignore_eos=False, max_tokens=64, stop_token_ids=[],
                  all_stop_token_ids=[fakes.STOP])
    values.update(overrides)
    return SimpleNamespace(**values)


def sampling_metadata(temperature=0.7, top_p=0.9, top_k=None, generators=None, argmax_invariant=(), **overrides):
    """vLLM's ``SamplingMetadata`` of a step whose one request samples."""
    values = dict(all_greedy=False, all_random=True, max_num_logprobs=None, no_penalties=True,
                  allowed_token_ids_mask=None, bad_words_token_ids={},
                  logitsprocs=SimpleNamespace(non_argmax_invariant=[], argmax_invariant=list(argmax_invariant)),
                  temperature=torch.tensor([temperature], dtype=torch.float32),
                  top_p=None if top_p is None else torch.tensor([top_p], dtype=torch.float32),
                  top_k=None if top_k is None else torch.tensor([top_k], dtype=torch.int32),
                  generators=generators or {})
    values.update(overrides)
    return SimpleNamespace(**values)


# ---- which requests -------------------------------------------------------------------------------------------------
def test_sampled_walk_is_opt_in_and_for_plain_sampling_only():
    greedy_step, greedy = fakes.sampling_metadata(), fakes.greedy_params()
    min_p = fakes.builtin_processor("MinPLogitsProcessor", min_p_count=0)       # vLLM installs it for every batch
    with opted_in(False):
        assert unsupported(sampling_request()) and not CallParams.from_sampling_params(sampling_request()).draftable
        assert not unsupported(sampling_request(temperature=0.0))
        assert ops.sampling_mode(sampling_metadata(), sampling_request()) is None
        assert ops.sampling_mode(greedy_step, greedy) == "greedy"
    with opted_in():
        assert not unsupported(sampling_request()) and CallParams.from_sampling_params(sampling_request()).draftable
        assert not unsupported(sampling_request(temperature=0.0))
        assert not unsupported(sampling_request(temperature=1.5, top_p=1.0, top_k=20, seed=3))
        for change in (dict(temperature=1e-6), dict(min_p=0.1), dict(repetition_penalty=1.1),
                       dict(presence_penalty=0.5), dict(frequency_penalty=0.5), dict(min_tokens=3), dict(stop=["x"]),
                       dict(logit_bias={1: 1.0}), dict(ignore_eos=True), dict(structured_outputs="json")):
            assert unsupported(sampling_request(**change)), change
        assert ops.sampling_mode(greedy_step, greedy) == "greedy"
        assert ops.sampling_mode(sampling_metadata(), sampling_request()) == "sampled"
        assert ops.sampling_mode(sampling_metadata(argmax_invariant=[min_p]), sampling_request()) == "sampled"
        custom = type("CustomProcessor", (), {})()
        used = sampling_metadata()
        used.logitsprocs.non_argmax_invariant = [fakes.builtin_processor("LogitBiasLogitsProcessor", biases={0: 1.0})]
        refused = [(sampling_metadata(argmax_invariant=[min_p]), sampling_request(min_p=0.1)),
                   (sampling_metadata(argmax_invariant=[custom]), sampling_request()),
                   (used, sampling_request()),
                   (sampling_metadata(max_num_logprobs=1), sampling_request()),
                   (sampling_metadata(no_penalties=False), sampling_request()),
                   (sampling_metadata(allowed_token_ids_mask="mask"), sampling_request()),
                   (sampling_metadata(bad_words_token_ids={0: [[1]]}), sampling_request()),
                   (sampling_metadata(all_random=False), sampling_request()),       # greedy and sampling requests mixed
                   (sampling_metadata(), sampling_request(logprobs=1)),
                   (sampling_metadata(), sampling_request(prompt_logprobs=0)),
                   (sampling_metadata(), sampling_request(min_tokens=2)),
                   (sampling_metadata(), sampling_request(stop=["x"])),
                   (sampling_metadata(), sampling_request(logit_bias={1: 1.0})),
                   (sampling_metadata(), sampling_request(temperature=1e-6)),
                   (greedy_step, fakes.greedy_params(temperature=0.7))]
        for metadata, request in refused:
            assert ops.sampling_mode(metadata, request) is None


# ---- the distribution of every node ---------------------------------------------------------------------------------
def test_node_probabilities_equal_vllms_sampler_row_by_row():
    from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
    from vllm.v1.sample.sampler import Sampler
    generator = torch.Generator().manual_seed(11)
    sampler = TopKTopPSampler("processed_logprobs")
    for temperature, top_k, top_p in ((0.7, None, 0.9), (1.0, None, None), (0.5, 20, None), (1.3, 50, 0.8),
                                      (0.2, None, 0.95)):
        k = None if top_k is None else torch.tensor([top_k])
        p = None if top_p is None else torch.tensor([top_p])
        logits = (torch.randn((16, 4096), generator=generator) * 3).to(torch.bfloat16)     # the model's dtype
        before = logits.clone()
        ours = node_probs(logits, temperature=torch.tensor([temperature]), top_k=k, top_p=p)
        assert torch.equal(logits, before)              # the logits are left as they are
        assert ours.dtype == torch.float32 and torch.allclose(ours.sum(dim=-1), torch.ones(16))
        for row in range(16):                           # what vLLM computes when the row is a request of its own
            alone = Sampler.apply_temperature(logits[row:row + 1].to(torch.float32), torch.tensor([temperature]), True)
            theirs = sampler.forward_native(alone, {}, k, p)[1].exp()[0]
            assert torch.equal(theirs > 0, ours[row] > 0), (temperature, top_k, top_p, row)     # top-k / top-p cut
            assert torch.allclose(theirs, ours[row], rtol=1e-5, atol=1e-7), (temperature, top_k, top_p, row)
    fakes.raises(ValueError, node_probs, logits, temperature=torch.tensor([0.7, 0.9]))      # one request's values


# ---- the distribution of the emitted tokens -------------------------------------------------------------------------
class NearBoundary(ValueError):
    """A token's cumulative probability is within 2e-3 of top_p, where float32 and float64 may disagree."""


def exact_probs(row, temperature, top_k, top_p):
    """A node's distribution in float64 from the definitions: softmax(logits / T), restricted to the top_k most
    likely tokens, then to the nucleus (a token stays while the probability mass above it is below top_p), and
    renormalised."""
    scaled = [float(value) / temperature for value in row]
    largest = max(scaled)
    mass = [math.exp(value - largest) for value in scaled]
    order = sorted(range(len(mass)), key=lambda i: -mass[i])
    kept = order[:top_k] if top_k else order
    if top_p is not None:
        total, above, nucleus = sum(mass[i] for i in kept), 0.0, []
        for i in kept:
            if abs(above / total - top_p) < 2e-3:
                raise NearBoundary()
            if above / total < top_p:
                nucleus.append(i)
            above += mass[i]
        kept = nucleus
    total = sum(mass[i] for i in kept)
    return [mass[i] / total if i in kept else 0.0 for i in range(len(mass))]


def exact_emissions(tree, probs):
    """{emitted tokens: probability} of one pass of the sampled walk when every node draws from its own row."""
    out = {}

    def visit(node, emitted, mass):
        children = {}
        for i in range(tree["n_valid"] - 1, 0, -1):     # the walk takes the first row that drafts the token
            if tree["parents"][i] == node:
                children[tree["acc"][i]] = i
        for token, probability in enumerate(probs[node]):
            if probability == 0:
                continue
            if token in children:
                visit(children[token], emitted + (token,), mass * probability)
            else:
                out[emitted + (token,)] = out.get(emitted + (token,), 0.0) + mass * probability
    visit(0, (), 1.0)
    return out


def chi_square_tail(statistic, freedom):
    """Upper tail probability of the chi-square distribution (Wilson-Hilferty approximation)."""
    z = ((statistic / freedom) ** (1 / 3) - (1 - 2 / (9 * freedom))) / math.sqrt(2 / (9 * freedom))
    return 0.5 * math.erfc(z / math.sqrt(2))


def goodness_of_fit(counts, expected, passes):
    """(p-value of the chi-square test, total variation distance) of the emitted sequences against ``expected``."""
    cells, rare_expected, rare_observed = [], 0.0, 0
    for emitted, probability in expected.items():
        if probability * passes >= 5:
            cells.append((counts.get(emitted, 0), probability * passes))
        else:                                           # rare sequences share one cell
            rare_expected += probability * passes
            rare_observed += counts.get(emitted, 0)
    impossible = sum(count for emitted, count in counts.items() if emitted not in expected)
    if rare_expected > 0 or rare_observed or impossible:
        cells.append((rare_observed + impossible, max(rare_expected, 1e-12)))
    statistic = sum((observed - mean) ** 2 / mean for observed, mean in cells)
    distance = sum(abs(counts.get(emitted, 0) / passes - probability) for emitted, probability in expected.items())
    return chi_square_tail(statistic, len(cells) - 1), 0.5 * distance + 0.5 * impossible / passes


# Trees as the drafter builds them: rows in BFS order, distinct children, padding rows under the root with acc -1.
TREE = dict(parents=(-1, 0, 0, 0, 1, 1, 2, 4, 7), acc=(-1, 3, 5, 0, 1, 7, 9, 2, 2), n_valid=9)
CHAIN = dict(parents=(-1, 0, 1, 2, 3), acc=(-1, 4, 4, 1, 6), n_valid=5)
PADDED = dict(parents=(-1, 0, 0, 1, 1, 0, 0), acc=(-1, 2, 6, 3, 8, -1, -1), n_valid=5)
SETTINGS = [(TREE, 0.7, None, 0.9), (TREE, 1.0, None, None), (TREE, 0.5, 4, None), (TREE, 1.3, 6, 0.8),
            (CHAIN, 0.7, None, 0.9), (CHAIN, 1.0, None, None), (PADDED, 0.8, None, 0.95)]


def node_logits(tree, seed, vocab=10):
    """Random logits per node over ``vocab`` tokens, with the drafted tokens likely enough to be accepted often."""
    logits = torch.randn((len(tree["parents"]), vocab), generator=torch.Generator().manual_seed(seed),
                         dtype=torch.float64) * 1.5
    for i in range(1, tree["n_valid"]):
        logits[tree["parents"][i], tree["acc"][i]] += 2.5
    return logits


def logits_clear_of_the_nucleus_boundary(tree, temperature, top_k, top_p, first_seed):
    for seed in range(first_seed, first_seed + 50):
        logits = node_logits(tree, seed)
        try:
            return logits, [exact_probs(row.tolist(), temperature, top_k, top_p) for row in logits]
        except NearBoundary:
            continue
    raise AssertionError("no logits clear of the top-p boundary")


def emitted_counts(tree, logits, temperature, top_k, top_p, *, passes, seed, shared_noise=False):
    """How often each token sequence is emitted in ``passes`` independent passes over the same logits."""
    rows = len(tree["parents"])
    many = logits.to(torch.float32).repeat(passes, 1)                   # pass s holds rows s * rows ...
    settings = dict(temperature=torch.tensor([temperature]), top_k=None if top_k is None else torch.tensor([top_k]),
                    top_p=None if top_p is None else torch.tensor([top_p]))
    generator = torch.Generator().manual_seed(seed)
    if shared_noise:                                    # one draw of noise for all nodes of a pass
        probs = node_probs(many, **settings).view(passes, rows, -1)
        noise = torch.empty((passes, 1, probs.shape[-1])).exponential_(generator=generator)
        targets = probs.div(noise).argmax(dim=-1).to(torch.int32).view(-1)
    else:
        targets = node_targets(many, generator=generator, **settings)
    return Counter(ops.walk_reference(row, tree["parents"], tree["acc"], tree["n_valid"])[0]
                   for row in targets.view(passes, rows).tolist())


def test_sampled_walk_emits_the_target_distribution():
    for number, (tree, temperature, top_k, top_p) in enumerate(SETTINGS):
        logits, probs = logits_clear_of_the_nucleus_boundary(tree, temperature, top_k, top_p, 100 * (number + 1))
        expected = exact_emissions(tree, probs)
        assert abs(sum(expected.values()) - 1) < 1e-12
        accepted = sum(probability * (len(emitted) - 1) for emitted, probability in expected.items())
        assert accepted > 0.3                           # the walk descends often enough to test the deeper nodes
        counts = emitted_counts(tree, logits, temperature, top_k, top_p, passes=PASSES, seed=number)
        p_value, distance = goodness_of_fit(counts, expected, PASSES)
        assert p_value > 1e-3 and distance < 0.015, (number, p_value, distance)


def test_shared_noise_is_rejected():
    """Nodes that share their noise emit correlated tokens. The goodness-of-fit test must tell that apart."""
    tree = dict(parents=(-1, 0, 1, 2), acc=(-1, 2, 2, 2), n_valid=4)
    logits = torch.tensor([0.3, -0.2, 1.0, 0.1, -1.0, 0.4], dtype=torch.float64).repeat(4, 1)      # equal rows
    expected = exact_emissions(tree, [exact_probs(row.tolist(), 1.0, None, None) for row in logits])
    counts = emitted_counts(tree, logits, 1.0, None, None, passes=50_000, seed=3)
    independent = goodness_of_fit(counts, expected, 50_000)
    counts = emitted_counts(tree, logits, 1.0, None, None, passes=50_000, seed=3, shared_noise=True)
    shared = goodness_of_fit(counts, expected, 50_000)
    assert independent[0] > 1e-3 and independent[1] < 0.02, independent
    assert shared[0] < 1e-12 and shared[1] > 0.1, shared


# ---- the walk kernel and the runner hooks ---------------------------------------------------------------------------
def spec_of(tree, root=7):
    depth = [0]
    for parent in tree["parents"][1:]:
        depth.append(depth[parent] + 1)
    acc = (root,) + tuple(tree["acc"][1:])
    tok = tuple(token if i < tree["n_valid"] else 0 for i, token in enumerate(acc))        # padding rows hold token 0
    return TreeSpec(tok, tuple(tree["parents"]), tuple(depth), acc, ops.tree_ancestors(tree["parents"]),
                    tree["n_valid"])


def test_walk_kernel_on_sampled_targets():
    walk = WalkBuffers(torch.device("cpu"))
    generator, rng = torch.Generator().manual_seed(5), random.Random(5)
    for tree in (TREE, CHAIN, PADDED):
        walk.stage(spec_of(tree))
        for _ in range(20):
            logits = node_logits(tree, rng.randrange(10 ** 6)).to(torch.float32)
            targets = node_targets(logits, temperature=torch.tensor([0.8]), top_p=torch.tensor([0.9]),
                                   generator=generator)
            assert targets.dtype == torch.int32 and targets.shape == (len(tree["parents"]),)
            emitted, path = ops.walk_reference(targets.tolist(), tree["parents"], tree["acc"], tree["n_valid"])
            assert walk.walk(targets)[0].tolist() == list(emitted) + [-1] * (16 - len(emitted))
            assert walk.path.tolist()[:len(path)] == list(path) and walk.accepted.tolist() == [len(path) - 1]
            # the greedy walk is the same walk on the most likely token of every node
            most_likely = torch.argmax(logits, dim=-1).to(torch.int32)
            assert walk.sample(logits).tolist() == walk.walk(most_likely).tolist()


def sampled_pass(tree, request, metadata, logits, seed):
    """One tree pass of the request "r" through the runner hooks, with the global generator seeded before the
    sampler runs. Returns (walk mode, sampler output row, (cache after, cache before, the request's slots))."""
    spec = spec_of(tree)
    rows = [dict(rid="r", tokens=list(spec.tok), ctx=500, slots=list(range(20, 36)))]
    runner = fakes.step_runner(rows, params={"r": request}, metadata=metadata)
    cache = torch.randn((2, 4, 16, 2, 8), generator=torch.Generator().manual_seed(1))
    before = cache.clone()
    with fakes.cpu_verification([cache]):
        verifier = fakes.make_verifier(runner)
        verifier.offer("r", spec)
        verifier.after_prepare(fakes.scheduler_output(rows), [len(spec.tok)], object())
        TREE_STAGE.consume(1, len(spec.tok))
        torch.manual_seed(seed)
        output = verifier.sample(logits, object(), None)
    return verifier.mode, output.sampled_token_ids[0].tolist(), (cache, before, rows[0]["slots"])


def test_runner_walks_sampled_targets():
    for tree in (TREE, CHAIN):
        for seed in range(4):
            logits = node_logits(tree, 1000 + seed).to(torch.float32)
            metadata = sampling_metadata(temperature=0.7, top_p=0.9)
            with opted_in():
                mode, emitted_row, caches = sampled_pass(tree, sampling_request(), metadata, logits, seed)
                cache, before, slots = caches
                torch.manual_seed(seed)                 # the same draws from the global generator
                targets = node_targets(logits, **request_sampling(metadata))
            emitted, path = ops.walk_reference(targets.tolist(), tree["parents"], tree["acc"], tree["n_valid"])
            assert mode == "sampled" and emitted_row == list(emitted) + [-1] * (16 - len(emitted))
            assert torch.equal(cache, fakes.moved_cache(before, slots, path))
            # a seeded request draws from its own generator
            seeded = sampling_metadata(generators={0: torch.Generator().manual_seed(seed)})
            with opted_in():
                emitted_row = sampled_pass(tree, sampling_request(seed=seed), seeded, logits, 999)[1]
            again = sampling_metadata(generators={0: torch.Generator().manual_seed(seed)})
            emitted = ops.walk_reference(node_targets(logits, **request_sampling(again)).tolist(), tree["parents"],
                                         tree["acc"], tree["n_valid"])[0]
            assert emitted_row[:len(emitted)] == list(emitted)
        logits = node_logits(tree, 2).to(torch.float32)
        with opted_in(False):                           # not opted in: a tree is never staged for a sampling request
            fakes.raises(RuntimeError, sampled_pass, tree, sampling_request(), sampling_metadata(), logits, 0)
        with opted_in():                                # a greedy request keeps the greedy walk
            mode, emitted_row, _ = sampled_pass(tree, fakes.greedy_params(), fakes.sampling_metadata(), logits, 0)
        emitted = ops.walk_reference(torch.argmax(logits, dim=-1).tolist(), tree["parents"], tree["acc"],
                                     tree["n_valid"])[0]
        assert mode == "greedy" and emitted_row[:len(emitted)] == list(emitted)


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
