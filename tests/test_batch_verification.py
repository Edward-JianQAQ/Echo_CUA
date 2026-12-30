"""Tree verification of several requests per pass (an engine with ``max_num_seqs > 1``), on the CPU.

* padding: every draft of a multi-request step is padded to 15 tokens so that the step is one uniform batch; a
  padded draft is verified like the draft itself;
* the batched greedy walk and the batched KV compaction (Triton kernels under the interpreter) equal their CPU
  references and, request by request, the one-request path;
* the runner hooks: the offered trees of a step are staged in their requests' rows (chains are walked as
  one-path trees); M-RoPE rows; the guards against padded batches;
* the proposer: one identity per request id, padded drafts, main paths, one batched GRU forward per step,
  recycled drafts and held responses per episode.

``fakes.step_runner`` stands in for vLLM's model runner and ``fakes.ScriptedDrafter`` for the drafter.
"""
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
from echotree.drafter import Chain, TreeSpec, make_tree_spec  # noqa: E402
from echotree.vllm import batch as batch_ops  # noqa: E402
from echotree.vllm import tree as ops  # noqa: E402
from echotree.vllm.attention import TREE_STAGE  # noqa: E402
from echotree.vllm.kernels import WalkBuffers  # noqa: E402

STOP = fakes.STOP
CACHE_SHAPE = (2, 8, 16, 2, 8)      # keys and values of one decoder layer: 8 blocks of 16 slots, 2 heads, 8 dims
SLOTS = 8 * 16


def chain_row(rng, tokens=16):
    """The scheduled tokens of a request with a chain draft: its last sampled token, then the drafts."""
    return [rng.randint(1000, 1020) for _ in range(tokens)]


def chain_top1(tokens, rng):
    """Targets of a chain row: the target agrees with the first k drafts (k random), then differs."""
    k = rng.randint(0, len(tokens) - 1)
    return [tokens[i + 1] if i < k else 3000 + i for i in range(len(tokens))]


def no_stock_sampler(*args):
    raise AssertionError("vLLM's sampler must not verify a staged step")


# ---- padding and chains ---------------------------------------------------------------------------------------------
def test_engines_with_several_requests_per_pass():
    def engine(max_num_seqs):
        return SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    assert batch_ops.batch_mode(engine(8)) is True and batch_ops.batch_mode(engine(2)) is True
    assert batch_ops.batch_mode(engine(1)) is False and batch_ops.batch_mode(None) is False


def test_padding_does_not_change_what_is_verified():
    rng = random.Random(1)
    for _ in range(300):
        spec = fakes.random_tree(rng, rows=rng.randint(2, 16))
        padded = batch_ops.pad_tree(spec)
        fakes.check_tree(padded)
        assert padded.n_valid == spec.n_valid and padded.tok[:len(spec.tok)] == spec.tok
        top1 = fakes.model_top1(spec, rng)
        longer = top1 + [rng.choice((0, 7, spec.tok[1])) for _ in range(16 - len(top1))]       # any targets there
        assert ops.walk_reference(longer, padded.parent, padded.acc_tok, padded.n_valid) == \
            ops.walk_reference(top1, spec.parent, spec.acc_tok, spec.n_valid)
    full = fakes.random_tree(rng)
    assert batch_ops.pad_tree(full) is full
    fakes.raises(ValueError, batch_ops.pad_tree, full, 8)
    assert batch_ops.pad_chain([5, 6]) == [5, 6] + [0] * 13 and batch_ops.pad_chain([]) == [0] * 15
    assert batch_ops.pad_chain([5, 6], 4, 9) == [5, 6, 9, 9]
    fakes.raises(ValueError, batch_ops.pad_chain, list(range(16)))


def test_chain_row_is_walked_like_greedy_rejection():
    rng = random.Random(2)
    for _ in range(300):
        tokens = chain_row(rng, rng.randint(2, 16))
        spec = batch_ops.chain_spec(tokens)
        assert spec.n_valid == len(tokens) and spec.parent == tuple(range(-1, len(tokens) - 1))
        top1 = chain_top1(tokens, rng)
        accepted = 0                    # vLLM's greedy rejection: drafts are accepted up to the first mismatch
        while accepted < len(tokens) - 1 and tokens[accepted + 1] == top1[accepted]:
            accepted += 1
        emitted, path = ops.walk_reference(top1, spec.parent, spec.acc_tok, spec.n_valid)
        assert emitted == tuple(top1[:accepted + 1]) == fakes.sequential_decode(spec, top1)
        assert path == tuple(range(accepted + 1))
    fakes.raises(ValueError, batch_ops.chain_spec, [])
    fakes.raises(ValueError, batch_ops.chain_spec, list(range(17)))


def test_main_path_takes_the_first_child_at_every_depth():
    rng = random.Random(3)
    for _ in range(300):
        spec = fakes.random_tree(rng, rows=rng.randint(2, 16))
        tokens, node = [], 0
        while True:
            children = [i for i in range(1, spec.n_valid) if spec.parent[i] == node]
            if not children:
                break
            node = min(children)        # rows are in priority order
            tokens.append(spec.tok[node])
        assert batch_ops.main_path(spec) == tokens and len(tokens) >= 1
        # offered as a chain, the main path is accepted in full when the target follows it
        chain = batch_ops.chain_spec([spec.tok[0]] + tokens)
        emitted, _ = ops.walk_reference(tokens + [7], chain.parent, chain.acc_tok, chain.n_valid)
        assert emitted == tuple(tokens + [7])
    assert batch_ops.main_path(make_tree_spec(5, [], [], [], pad_to=4)) == []


def test_next_step_is_mixed_when_a_request_prefills_or_ends():
    assert batch_ops.predict_mixed([[1], [2]], [False, False]) is False
    assert batch_ops.predict_mixed([[1], []], [False]) is True              # a request still computes its prompt
    assert batch_ops.predict_mixed([[1], [2]], [False, True]) is True       # a response ended: a new request may follow
    assert batch_ops.predict_mixed([], []) is False


# ---- the batched kernels --------------------------------------------------------------------------------------------
def test_batched_walk_kernel_equals_the_one_request_walk():
    rng = random.Random(4)
    single = WalkBuffers(torch.device("cpu"))
    for requests, queries in ((1, 16), (2, 16), (3, 16), (8, 16), (5, 8), (4, 2)):
        for _ in range(4):
            specs, top1 = [], []
            for _ in range(requests):
                if rng.random() < 0.3:
                    tokens = chain_row(rng, queries)
                    specs.append(batch_ops.chain_spec(tokens))
                    top1.append(chain_top1(tokens, rng))
                else:
                    specs.append(fakes.random_tree(rng, rows=queries))
                    top1.append(fakes.model_top1(specs[-1], rng))
            walk = batch_ops.BatchWalkBuffers(torch.device("cpu"), 8)
            walk.stage(specs)
            output = walk.sample(fakes.logits_for(sum(top1, [])))
            assert output.shape == (requests, 16) and output.dtype == torch.int32
            assert batch_ops.walk_reference_batch(top1, specs) == [
                ops.walk_reference(row, spec.parent, spec.acc_tok, spec.n_valid) for row, spec in zip(top1, specs)]
            for b, (emitted, path) in enumerate(batch_ops.walk_reference_batch(top1, specs)):
                assert emitted == fakes.sequential_decode(specs[b], top1[b])
                assert output[b].tolist() == list(emitted) + [-1] * (16 - len(emitted))
                assert walk.path[b].tolist() == list(path) + [-1] * (16 - len(path))
                assert walk.accepted[b].item() == len(path) - 1
                single.stage(specs[b])
                alone = single.walk(torch.tensor(top1[b], dtype=torch.int32))
                assert alone[0].tolist() == output[b].tolist() and single.path.tolist() == walk.path[b].tolist()
    walk = batch_ops.BatchWalkBuffers(torch.device("cpu"), 2)
    fakes.raises(ValueError, walk.stage, [fakes.random_tree(rng)] * 3)                       # more requests than rows
    fakes.raises(ValueError, walk.stage, [fakes.random_tree(rng), fakes.random_tree(rng, rows=8)])
    walk.stage([fakes.random_tree(rng)] * 2)
    fakes.raises(ValueError, walk.walk, torch.zeros(16, dtype=torch.int32))                  # 2 x 16 targets needed
    fakes.raises(ValueError, batch_ops.BatchWalkBuffers, torch.device("cpu"), 0)


def random_path(rng, rows):
    """An accepted node path as the walk gives it: the root, then rows in increasing order."""
    return [0] + sorted(rng.sample(range(1, rows), rng.randint(0, rows - 1)))


def test_batched_compaction_kernel_moves_every_requests_nodes():
    rng = random.Random(5)
    for dtype in (torch.float32, torch.bfloat16):
        for requests, queries in ((1, 16), (3, 16), (8, 16), (4, 8)):
            for _ in range(3):
                cache = torch.randn(CACHE_SHAPE).to(dtype)
                slots = rng.sample(range(SLOTS), requests * queries)
                paths = [random_path(rng, queries) for _ in range(requests)]
                want = cache
                for b, path in enumerate(paths):        # the requests hold disjoint slots
                    want = fakes.moved_cache(want, slots[b * queries:(b + 1) * queries], path)
                by_reference = batch_ops.compact_reference_batch(cache.clone(), slots, paths, queries)
                by_kernel = cache.clone()
                table = torch.full((requests, 16), -1, dtype=torch.int32)
                for b, path in enumerate(paths):
                    table[b, :len(path)] = torch.tensor(path, dtype=torch.int32)
                batch_ops.compact_kv_batch(by_kernel, torch.tensor(slots, dtype=torch.int64), table,
                                           torch.tensor([len(path) - 1 for path in paths], dtype=torch.int32),
                                           queries=queries, device_type="cpu")
                assert torch.equal(by_reference, want) and torch.equal(by_kernel, want)
    cache, two = torch.zeros(CACHE_SHAPE), torch.zeros(2, dtype=torch.int32)
    paths = torch.zeros((2, 16), dtype=torch.int32)
    for slots, table, counts, queries in ((torch.zeros(16, dtype=torch.int64), paths, two, 16),     # too few slots
                                          (torch.zeros(32, dtype=torch.int64), paths[:1], two, 16),
                                          (torch.zeros(32, dtype=torch.int32), paths, two, 16),
                                          (torch.zeros(64, dtype=torch.int64), paths, two, 17)):
        fakes.raises(ValueError, batch_ops.compact_kv_batch, cache, slots, table, counts, queries=queries,
                     device_type="cpu")


# ---- the runner hooks -----------------------------------------------------------------------------------------------
def three_requests(rng, queries=16):
    """A step of three requests: "r0" and "r1" with offered trees, "r2" with a chain draft. Returns the runner
    rows and the trees."""
    trees = {"r0": fakes.random_tree(rng, rows=queries), "r1": fakes.random_tree(rng, rows=queries)}
    slots = rng.sample(range(SLOTS), 3 * queries)
    rows = [dict(rid="r0", tokens=list(trees["r0"].tok), ctx=400, slots=slots[:queries]),
            dict(rid="r1", tokens=list(trees["r1"].tok), ctx=900, slots=slots[queries:2 * queries]),
            dict(rid="r2", tokens=chain_row(rng, queries), ctx=1300, slots=slots[2 * queries:])]
    return rows, trees


def prepared(rows, trees, counts=None, draft_logits=True, **options):
    """A verifier after ``after_prepare`` of a step with ``rows``, for which ``trees`` were offered."""
    runner = fakes.step_runner(rows, max_num_seqs=8, **options)
    verifier = fakes.make_verifier(runner)
    for request_id, spec in trees.items():
        verifier.offer(request_id, spec)
    counts = [len(row["tokens"]) for row in rows] if counts is None else counts
    verifier.after_prepare(fakes.scheduler_output(rows), np.array(counts), object() if draft_logits else None)
    return verifier, runner


def test_uniform_decode_step_stages_every_tree_and_walks_every_request():
    from vllm.v1.outputs import SamplerOutput
    rng = random.Random(6)
    accepted = []
    for queries in (16, 8, 16, 16):
        rows, trees = three_requests(rng, queries)
        cache = torch.randn(CACHE_SHAPE)
        before = cache.clone()
        sequential = fakes.step_runner(rows).positions
        with fakes.cpu_verification([cache]):
            verifier, runner = prepared(rows, trees)
            assert verifier.batch and verifier.current_batch is not None and verifier.current is None
            assert not verifier.pending and sorted(TREE_STAGE.rows) == [0, 1]       # the chain row stays causal
            for b, request_id in enumerate(("r0", "r1")):                          # positions by depth, per request
                assert runner.positions[b * queries:(b + 1) * queries].tolist() == [
                    rows[b]["ctx"] + depth for depth in trees[request_id].depth]
            assert torch.equal(runner.positions[2 * queries:], sequential[2 * queries:])
            TREE_STAGE.consume(3, queries)                                         # the attention builder
            specs = [trees["r0"], trees["r1"], batch_ops.chain_spec(rows[2]["tokens"])]
            top1 = [fakes.model_top1(specs[0], rng), fakes.model_top1(specs[1], rng),
                    chain_top1(rows[2]["tokens"], rng)]
            output = verifier.sample(fakes.logits_for(sum(top1, [])), object(), no_stock_sampler)
        assert isinstance(output, SamplerOutput) and output.sampled_token_ids.shape == (3, queries)
        assert verifier.current_batch is None
        want = before
        for b, spec in enumerate(specs):
            emitted = fakes.sequential_decode(spec, top1[b])
            assert output.sampled_token_ids[b].tolist() == list(emitted) + [-1] * (queries - len(emitted))
            path = ops.walk_reference(top1[b], spec.parent, spec.acc_tok, spec.n_valid)[1]
            want = fakes.moved_cache(want, rows[b]["slots"], path)
            accepted.append(len(path) - 1)
        assert torch.equal(cache, want)
        assert [verifier.take_passes(request_id) for request_id in ("r0", "r1", "r2")] == [
            dict(prefill=0, tree=1, chain=0, plain=0), dict(prefill=0, tree=1, chain=0, plain=0),
            dict(prefill=0, tree=0, chain=1, plain=0)]
        assert verifier.batch_steps == dict(steps=1, multi=1, eligible=1, staged=1, rows_staged=2, rows_walked=3,
                                            dropped_offers=0, non_greedy_steps=0)
    assert len(set(accepted)) > 3 and max(accepted) > 3, accepted


def test_other_steps_stage_nothing():
    rng = random.Random(7)
    uniform = ("no tree offered", "a request is not greedy")        # uniform decode steps, but without a tree to stage
    for case in ("a request prefills", "unequal token counts", "a request has no drafts", "no draft logits") + uniform:
        rows, trees = three_requests(rng)
        options = {}
        if case == "a request prefills":
            options = dict(prefilling=("r2",))
        elif case == "unequal token counts":
            rows[2]["tokens"], rows[2]["slots"] = rows[2]["tokens"][:7], rows[2]["slots"][:7]
        elif case == "no tree offered":
            trees = {}
        elif case == "a request is not greedy":         # the walk would replace this request's sampler too
            options = dict(params={"r2": fakes.greedy_params(temperature=0.7)})
        runner = fakes.step_runner(rows, max_num_seqs=8, **options)
        verifier = fakes.make_verifier(runner)
        for request_id, spec in trees.items():
            verifier.offer(request_id, spec)
        scheduled = fakes.scheduler_output(rows)
        if case == "a request has no drafts":           # sixteen tokens to compute again, none of them a draft
            del scheduled.scheduled_spec_decode_tokens["r2"]
        sequential = runner.positions.clone()
        verifier.after_prepare(scheduled, np.array([len(row["tokens"]) for row in rows]),
                               None if case == "no draft logits" else object())
        assert verifier.current_batch is None and verifier.current is None, case
        assert not TREE_STAGE.rows and not verifier.pending and torch.equal(runner.positions, sequential), case
        logits = torch.zeros((sum(len(row["tokens"]) for row in rows), 4))
        assert verifier.sample(logits, object(), lambda *args: "vLLM's output") == "vLLM's output"
        steps, passes = verifier.batch_steps, {rid: verifier.take_passes(rid) for rid in ("r0", "r1", "r2")}
        assert passes["r0"] == dict(prefill=0, tree=0, chain=1, plain=0), case      # vLLM verifies a chain of drafts
        assert steps["staged"] == 0 and steps["eligible"] == (case in uniform), case
        assert steps["non_greedy_steps"] == (case == "a request is not greedy"), case
        if case in ("a request prefills", "a request has no drafts"):
            assert passes["r2"] == dict(prefill=1, tree=0, chain=0, plain=0), case


def test_offers_follow_their_requests():
    rng = random.Random(8)
    rows, trees = three_requests(rng)
    # an offer for a request that the next step does not schedule is dropped
    verifier = fakes.make_verifier(fakes.step_runner(rows[:2], max_num_seqs=8))
    for request_id, spec in trees.items():
        verifier.offer(request_id, spec)
    verifier.offer("r2", fakes.random_tree(rng))
    verifier.after_prepare(fakes.scheduler_output(rows[:2]), np.array([16, 16]), object())
    assert verifier.batch_steps["dropped_offers"] == 1 and not verifier.pending and verifier.current_batch is not None
    # every request of a staged step is in flight: none of them can be cleared before the sampler ran
    for request_id in ("r0", "r1"):
        fakes.raises(RuntimeError, verifier.clear_request, request_id)
    TREE_STAGE.consume(2, 16)
    with fakes.cpu_verification([torch.zeros(CACHE_SHAPE)]):
        verifier.sample(fakes.logits_for([7] * 32), object(), no_stock_sampler)
    verifier.clear_request("r0")
    # the request comes back without an offer: an ordinary step
    verifier.runner = fakes.step_runner(rows, max_num_seqs=8)
    verifier.after_prepare(fakes.scheduler_output(rows), np.array([16, 16, 16]), object())
    assert verifier.current_batch is None and verifier.batch_steps["eligible"] == 2


def test_lone_request_takes_the_one_request_path():
    rng = random.Random(9)
    spec = fakes.random_tree(rng)
    rows = [dict(rid="r", tokens=list(spec.tok), ctx=700, slots=rng.sample(range(SLOTS), 16))]
    cache = torch.randn(CACHE_SHAPE)
    before = cache.clone()
    with fakes.cpu_verification([cache]):
        verifier, runner = prepared(rows, {"r": spec})
        assert verifier.batch and verifier.current == ("r", 0, spec) and verifier.current_batch is None
        assert runner.positions[:16].tolist() == [700 + depth for depth in spec.depth]
        TREE_STAGE.consume(1, 16)
        top1 = fakes.model_top1(spec, rng)
        output = verifier.sample(fakes.logits_for(top1), object(), no_stock_sampler)
    emitted, path = ops.walk_reference(top1, spec.parent, spec.acc_tok, spec.n_valid)
    assert output.sampled_token_ids.tolist() == [list(emitted) + [-1] * (16 - len(emitted))]
    assert torch.equal(cache, fakes.moved_cache(before, rows[0]["slots"], path))
    assert verifier.batch_steps["multi"] == 0 and verifier.batch_steps["steps"] == 1


def test_mrope_rows_of_every_staged_tree_are_offset():
    rng = random.Random(10)
    rows, trees = three_requests(rng)
    delta = -2689
    plain = fakes.step_runner(rows, mrope_delta=delta)
    device, host, sequential = plain.mrope_positions.gpu, plain.mrope_positions.cpu, plain.positions
    verifier, runner = prepared(rows, trees, mrope_delta=delta)
    assert verifier.current_batch is not None and sorted(TREE_STAGE.rows) == [0, 1]
    for b, request_id in enumerate(("r0", "r1")):
        depth = trees[request_id].depth
        for axis in range(3):                           # all three rows: the position of the node's depth
            assert runner.mrope_positions.gpu[axis, b * 16:(b + 1) * 16].tolist() == [
                delta + rows[b]["ctx"] + d for d in depth]
        assert runner.positions[b * 16:(b + 1) * 16].tolist() == [rows[b]["ctx"] + d for d in depth]
    assert torch.equal(runner.mrope_positions.gpu[:, 32:], device[:, 32:])          # the chain request
    assert torch.equal(runner.positions[32:], sequential[32:]) and torch.equal(runner.mrope_positions.cpu, host)
    # rows that differ, as over an image, are refused
    runner = fakes.step_runner(rows, max_num_seqs=8, mrope_delta=delta)
    runner.mrope_positions.np[1, 16 + 2] += 5
    verifier = fakes.make_verifier(runner)
    for request_id, spec in trees.items():
        verifier.offer(request_id, spec)
    error = fakes.raises(RuntimeError, verifier.after_prepare, fakes.scheduler_output(rows), np.array([16] * 3),
                         object())
    assert "M-RoPE" in str(error)


def test_guards_against_padded_uniform_decodes():
    """A uniform decode of b requests must have its own CUDA-graph size: a batch padded with extra requests would
    reach the attention builder with rows of an earlier step."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from echotree.vllm.runner import EchoTreeModelRunner, check_capture_sizes, check_dispatch
    full, piecewise = SimpleNamespace(name="FULL"), SimpleNamespace(name="PIECEWISE")
    check_dispatch(full, SimpleNamespace(num_reqs=3, uniform=True), 3)
    check_dispatch(piecewise, SimpleNamespace(num_reqs=4, uniform=False), 3)
    check_dispatch(full, SimpleNamespace(num_reqs=None, uniform=True), 3)
    fakes.raises(RuntimeError, check_dispatch, full, SimpleNamespace(num_reqs=4, uniform=True), 3)
    engine = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4),
                             compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4, 16, 32, 48, 64, 80]))
    check_capture_sizes(engine)
    engine.compilation_config.cudagraph_capture_sizes = [16, 32, 64]
    assert "48" in str(fakes.raises(RuntimeError, check_capture_sizes, engine))
    # the runner checks every real step of a multi-request engine, not graph capture and not one-request engines
    stock = GPUModelRunner._determine_batch_execution_and_padding
    GPUModelRunner._determine_batch_execution_and_padding = lambda self, **kwargs: (
        full, SimpleNamespace(num_reqs=4, uniform=True))
    try:
        runner = object.__new__(EchoTreeModelRunner)
        runner.input_batch = SimpleNamespace(num_computed_tokens_cpu=np.array([400] * 3),
                                             num_prompt_tokens=np.array([300] * 3))
        step = dict(num_tokens=48, num_reqs=3, num_scheduled_tokens_np=None, max_num_scheduled_tokens=16,
                    use_cascade_attn=False)
        runner.tree_verifier = SimpleNamespace(batch=True)
        fakes.raises(RuntimeError, runner._determine_batch_execution_and_padding, **step)
        assert runner._determine_batch_execution_and_padding(**step, force_uniform_decode=True)[0] is full
        runner.tree_verifier = SimpleNamespace(batch=False)
        assert runner._determine_batch_execution_and_padding(**step)[0] is full
    finally:
        GPUModelRunner._determine_batch_execution_and_padding = stock


# ---- the proposer ---------------------------------------------------------------------------------------------------
def scripted_proposer(drafts, requests="", max_num_seqs=8, **options):
    """A proposer whose drafter is scripted (``drafts``: episode -> draft), with one open request per letter of
    ``requests``, request "a" in episode "ep-a" and so on. Returns (proposer, runner)."""
    proposer, runner = fakes.make_proposer(max_num_seqs)
    proposer.drafter = fakes.ScriptedDrafter(drafts)
    for request_id in requests:
        fakes.open_request(proposer, runner, request_id, f"ep-{request_id}", **options)
    return proposer, runner


def test_requests_are_named_and_scheduled_by_their_ids():
    proposer, runner = scripted_proposer({})
    for request_id in "abc":
        proposer.begin(fakes.identity(request_id, f"ep-{request_id}"))
    fakes.raises(RuntimeError, proposer.begin, fakes.identity("a", "ep-a"))         # the id is taken
    fakes.raises(ValueError, proposer.begin, dict(request_id="d", episode="ep-d"))
    state = proposer.state()
    assert state["pending_identity"] is True and state["open_calls"] == 0 and "gru_batched" in state["batch"]
    for request_id in "ac":                             # vLLM schedules them in its own order
        fakes.schedule(proposer, runner, request_id)
    assert sorted(proposer.calls) == ["a", "c"] and list(proposer.identities) == ["b"]
    fakes.raises(RuntimeError, fakes.schedule, proposer, runner, "unnamed")
    fakes.raises(RuntimeError, proposer.reset)          # requests are open
    assert proposer.abort("b") == 0 and not proposer.identities
    fakes.raises(RuntimeError, proposer.abort, None)    # with several requests an abort names its request
    for request_id in "ac":
        proposer.abort(request_id)
    assert not proposer.calls and len(proposer.drafter.aborted) == 2
    proposer.reset()
    # an engine with one request per pass serves one request at a time
    proposer, _ = scripted_proposer({}, max_num_seqs=1)
    proposer.begin(fakes.identity("a", "ep-a"))
    fakes.raises(RuntimeError, proposer.begin, fakes.identity("b", "ep-b"))


def test_drafts_of_a_multi_request_step_are_padded_to_15_tokens():
    tree = fakes.random_tree(random.Random(11), rows=9)
    proposer, runner = scripted_proposer({"ep-a": tree, "ep-b": Chain((5, 6, 7)), "ep-c": None}, "abc")
    drafts = proposer.propose(*runner.step([("a", [10, 11]), ("b", [12]), ("c", [13, 14, 15])]))
    offered = runner.offers["a"]
    fakes.check_tree(offered)
    assert offered.n_valid == tree.n_valid and offered.tok[:9] == tree.tok and drafts[0] == list(offered.tok[1:])
    assert drafts[1] == [5, 6, 7] + [0] * 12            # padding tokens are accepted only if the target emits them
    assert drafts[2] == [0] * 15 and list(runner.offers) == ["a"]


def test_no_padding_for_a_lone_request_or_at_the_context_limit():
    from echotree.vllm.proposer import MAX_MODEL_LEN
    proposer, runner = scripted_proposer({"ep-a": Chain((5, 6)), "ep-b": Chain((7,))})
    fakes.open_request(proposer, runner, "a", "ep-a", prompt=range(MAX_MODEL_LEN - 12))
    fakes.open_request(proposer, runner, "b", "ep-b")
    assert proposer.propose(*runner.step([("b", [11])])) == [[7]]           # alone in its step: the draft as it is
    assert proposer.propose(*runner.step([("a", [10]), ("b", [11])])) == [[5, 6], [7] + [0] * 14]      # no room for "a"


def test_main_paths_are_offered_before_a_mixed_step():
    tree = fakes.random_tree(random.Random(12), rows=12)
    drafts = {"ep-a": tree, "ep-b": Chain((5, 6, 7)), "ep-c": None}
    for case in ("a request prefills", "a response ended"):
        proposer, runner = scripted_proposer(drafts, "abc")
        ended = [13, STOP] if case == "a response ended" else [13]
        step = runner.step([("a", [10, 11]), ("b", [12]), ("c", ended)],
                           prefilling=("c",) if case == "a request prefills" else ())
        # before a mixed step: the tree's main path is offered, and nothing is padded
        assert proposer.propose(*step) == [batch_ops.main_path(tree), [5, 6, 7], []] and not runner.offers
    proposer, runner = scripted_proposer(drafts, "abc")             # every request decodes on: trees, padded
    tokens = proposer.propose(*runner.step([("a", [10, 11]), ("b", [12]), ("c", [13])]))
    assert list(runner.offers) == ["a"] and all(len(draft) == 15 for draft in tokens)
    # a response that ended gets no draft; in the step after it, the others are padded again
    proposer, runner = scripted_proposer({}, "ab")
    assert proposer.propose(*runner.step([("a", [10, STOP]), ("b", [11])])) == [[], []]
    assert proposer.propose(*runner.step([("a", [10]), ("b", [11])])) == [[0] * 15, [0] * 15]


def test_one_drafter_call_per_step_and_the_batched_gru_switch():
    import echotree.vllm.proposer as proposer_module
    proposer, runner = scripted_proposer({}, "ab")
    step = runner.step([("a", [10]), ("b", [11])])
    proposer.student_batched = False
    proposer.propose(*step)
    proposer.student_batched = True
    proposer.propose(*step)
    assert proposer.drafter.batched == [False, True]                # one ``propose_many`` per step
    # the GRU's graphs for 2..max_num_seqs requests are captured when it is attached, not during a step
    captured = []

    class RecordingGru:
        late_captures = 0

        def __init__(self, *args, **kwargs):
            pass

        def capture_batch_graphs(self, sizes):
            captured.append(list(sizes))
            return list(sizes)
    saved = proposer_module.StudentDrafter, proposer_module.student_options
    proposer_module.StudentDrafter, proposer_module.student_options = RecordingGru, lambda config: {}
    try:
        for max_num_seqs, batched, sizes in ((8, True, [list(range(2, 9))]), (4, True, [[2, 3, 4]]), (8, False, []),
                                             (1, True, [])):
            captured.clear()
            proposer, _ = scripted_proposer({}, max_num_seqs=max_num_seqs)
            proposer.student_batched = batched
            proposer.attach_student(device="cpu")
            assert captured == sizes and proposer.student_graph_sizes == (sizes[0] if sizes else [])
            assert isinstance(proposer.drafter.student, RecordingGru)
            if max_num_seqs > 1:
                assert proposer.state()["batch"]["gru_graph_sizes"] == proposer.student_graph_sizes
    finally:
        proposer_module.StudentDrafter, proposer_module.student_options = saved


def test_recycled_drafts_and_held_responses_belong_to_their_episode():
    proposer, runner = scripted_proposer({}, "ab", output=(7, 8, 9))
    # a trial cancelled while it runs: its output becomes the recycled draft of its episode
    assert proposer.abort("a", keep=True) == 3 and proposer.resume == {"ep-a": (7, 8, 9)}
    fakes.open_request(proposer, runner, "c", "ep-a")
    fakes.open_request(proposer, runner, "d", "ep-d")
    assert [call.resume for call in proposer.drafter.began] == [None, None, (7, 8, 9), None] and proposer.resume == {}
    # a trial that finished is held: its episode takes no new request before it is committed or discarded
    runner.requests["b"].output_token_ids = [4, STOP]
    assert proposer.hold(fakes.returned("b", [4, STOP]))["held_tokens"] == 2
    error = fakes.raises(RuntimeError, proposer.begin, fakes.identity("e", "ep-b"))
    assert "held" in str(error)
    proposer.begin(fakes.identity("f", "ep-f"))                     # other episodes go on
    assert proposer.discard("b") == dict(kept_tokens=2) and proposer.resume == {"ep-b": (4, STOP)}
    proposer.begin(fakes.identity("e", "ep-b"))
    # two trials of one episode run together: the one cancelled last decides, also when it produced nothing
    fakes.open_request(proposer, runner, "x", "ep-x", output=())
    fakes.open_request(proposer, runner, "y", "ep-x", output=(6,))
    assert proposer.abort("y", keep=True) == 1 and proposer.resume["ep-x"] == (6,)
    assert proposer.abort("x", keep=True) == 0 and "ep-x" not in proposer.resume
    # forgetting an episode drops its responses and its recycled draft
    proposer.resume["ep-x"] = (1, 2)
    proposer.forget("ep-b")
    assert proposer.drafter.forgotten == ["ep-b"] and proposer.resume == {"ep-x": (1, 2)}


def test_proposer_and_verifier_over_several_steps():
    """Three requests through five steps with the real verifier: every padded step is a uniform decode, every
    offer is taken by the step it was made for, and every request emits what decoding it alone would emit."""
    rng = random.Random(13)
    kinds = {"ep-a": "tree", "ep-b": "chain", "ep-c": None}

    def draft(call, output):
        if kinds[call.episode] == "tree":
            return fakes.random_tree(rng, rows=rng.randint(4, 16), root=output[-1])
        if kinds[call.episode] == "chain":
            return Chain(tuple(rng.randint(1000, 1020) for _ in range(rng.randint(1, 15))))
        return None
    proposer, engine = scripted_proposer({episode: draft for episode in kinds}, "abc", prompt=range(300),
                                         params=fakes.sampling_params(2048))
    verifier = fakes.make_verifier(fakes.step_runner([], max_num_seqs=8))
    engine.tree_verifier = verifier
    outputs = {request_id: [rng.randint(500, 600)] for request_id in "abc"}
    cache, free_slots = torch.randn((2, 64, 16, 2, 8)), iter(range(64 * 16))
    with fakes.cpu_verification([cache]):
        for _ in range(5):
            drafts = proposer.propose(*engine.step([(request_id, outputs[request_id]) for request_id in "abc"]))
            assert all(len(tokens) == 15 for tokens in drafts)
            rows = [dict(rid=request_id, tokens=[outputs[request_id][-1]] + tokens,
                         ctx=300 + len(outputs[request_id]) - 1, slots=[next(free_slots) for _ in range(16)])
                    for request_id, tokens in zip("abc", drafts)]
            offers = {request_id: spec for request_id, (_, spec) in verifier.pending.items()}
            assert list(offers) == ["a"] and isinstance(offers["a"], TreeSpec)
            verifier.runner = fakes.step_runner(rows, max_num_seqs=8)
            verifier.after_prepare(fakes.scheduler_output(rows), np.array([16, 16, 16]), object())
            assert verifier.current_batch is not None and not verifier.pending
            TREE_STAGE.consume(3, 16)
            specs = [offers.get(row["rid"]) or batch_ops.chain_spec(row["tokens"]) for row in rows]
            top1 = [fakes.model_top1(spec, rng) for spec in specs]
            output = verifier.sample(fakes.logits_for(sum(top1, [])), object(), no_stock_sampler)
            for b, request_id in enumerate("abc"):
                emitted = fakes.sequential_decode(specs[b], top1[b])
                assert output.sampled_token_ids[b].tolist() == list(emitted) + [-1] * (16 - len(emitted))
                outputs[request_id] += list(emitted)
    assert verifier.batch_steps["staged"] == 5 and verifier.batch_steps["rows_walked"] == 15
    assert verifier.take_passes("a")["tree"] == 5
    assert verifier.take_passes("b")["chain"] == verifier.take_passes("c")["chain"] == 5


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
