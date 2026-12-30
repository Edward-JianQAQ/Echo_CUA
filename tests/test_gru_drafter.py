"""The GRU drafter: a greedy chain of 4 tokens and 64 ranked first tokens after the current response.

* checkpoints: width, depth and vocabulary come from the file; ``.safetensors`` and ``torch.save`` files load the
  same;
* the three modes (``exact``, ``block``, ``stream``) give what reading their context again from the start
  gives, also with the GRU state kept between passes, and agree with each other while the response fits one
  block;
* the shortlist option does not change the order of the ranked tokens;
* several requests per pass: ``propose_batch`` equals ``propose`` request by request while requests join, skip
  passes and leave; every request keeps its own state;
* the trained GRU drafters named in ``configs/`` load and draft (skipped where they are not downloaded).

The other tests use tiny random GRUs in float64 (see ``fakes.tiny_gru``).
"""
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import CallParams, Drafter, load_config  # noqa: E402
from echotree.drafter.student import StudentDrafter, load_shortlist  # noqa: E402

SHORTLIST = list(range(1000, 1600, 3))


def random_response(rng, length):
    return tuple(rng.randrange(1000, 3000) for _ in range(length))


# ---- checkpoints ----------------------------------------------------------------------------------------------------
def test_width_depth_and_vocabulary_come_from_the_checkpoint():
    gru = fakes.tiny_gru(width=48, layers=3, vocab=500)
    assert gru.model.embedding.weight.shape == (500, 48) and gru.model.bias.shape == (500,)
    assert gru.model.rnn.num_layers == 3
    prefix = tuple(range(100, 170))
    chain, first_tokens = gru.propose(prefix)
    assert (chain, first_tokens) == fakes.gru_from_scratch(gru, prefix)
    assert len(chain) == 4 and len(set(first_tokens)) == 64 and chain[0] == first_tokens[0]
    assert max(chain + first_tokens) < 500
    longer = fakes.tiny_gru(chain_length=6, num_alternatives=10)
    chain, first_tokens = longer.propose(prefix)
    assert len(chain) == 6 and len(first_tokens) == 10
    assert (chain, first_tokens) == fakes.gru_from_scratch(longer, prefix)
    fakes.raises(ValueError, fakes.tiny_gru, vocab=500, shortlist=[1, 2, 500])     # an id outside the vocabulary


def test_safetensors_and_torch_checkpoints_load_the_same():
    from_safetensors, from_torch = fakes.tiny_gru(suffix=".safetensors"), fakes.tiny_gru(suffix=".pt")
    a, b = from_safetensors.model.state_dict(), from_torch.model.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)
    prefix = tuple(range(2000, 2050))
    assert from_safetensors.propose(prefix) == from_torch.propose(prefix)


def test_checkpoint_checksum():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gru.safetensors"
        fakes.save_checkpoint(fakes.tiny_gru_state(), path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert StudentDrafter(path, sha256=digest).model.rnn.num_layers == 2
        error = fakes.raises(ValueError, StudentDrafter, path, sha256="0" * 64)
        assert "SHA256 mismatch" in str(error)


# ---- reading the response -------------------------------------------------------------------------------------------
def test_modes_equal_reading_the_context_again():
    rng = random.Random(0)
    grus = {mode: fakes.tiny_gru(mode=mode) for mode in ("exact", "block", "stream")}
    responses = [random_response(rng, 200) for _ in range(2)]
    passes = 0

    def check(prefix):
        drafts = {mode: gru.propose(prefix) for mode, gru in grus.items()}
        for mode, gru in grus.items():
            assert drafts[mode] == fakes.gru_from_scratch(gru, prefix), (mode, len(prefix))
        if len(prefix) + 3 <= 64:                       # the whole context is one block: the modes agree
            assert drafts["exact"] == drafts["block"] == drafts["stream"]
    for response in (responses[0], responses[1], responses[0][:130]):    # a new response, then a shorter one
        p = 1
        while p < len(response):
            check(response[:p])
            passes += 1
            p += rng.choice((1, 2, 3, 5))
        for p in (61, 62, 63, 64, 65, 127, 128):        # chains around a block start
            check(response[:p])
    assert passes > 150
    check(())                                           # before the first output token: the empty-context token
    # two tokens into the second block, the two modes read different contexts
    assert grus["block"].propose(responses[0][:66]) != grus["stream"].propose(responses[0][:66])


def test_shortlist_restricts_the_readout():
    short = fakes.tiny_gru(mode="block", shortlist=SHORTLIST)
    ranking = fakes.tiny_gru(mode="block", num_alternatives=fakes.TINY_VOCAB)       # the same weights, all tokens
    allowed = set(SHORTLIST)
    for prefix in (tuple(range(1000, 1100)), (7,), tuple(range(3000, 3063))):
        chain, first_tokens = short.propose(prefix)
        assert (chain, first_tokens) == fakes.gru_from_scratch(short, prefix)
        assert set(chain) | set(first_tokens) <= allowed and len(set(first_tokens)) == 64
        ranked = [token for token in ranking.propose(prefix)[1] if token in allowed]
        assert list(first_tokens) == ranked[:64] and chain[0] == ranked[0]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "shortlist.json"
        path.write_text(json.dumps(dict(ids=SHORTLIST)))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert load_shortlist(path) == load_shortlist(path, digest) == SHORTLIST
        fakes.raises(ValueError, load_shortlist, path, "0" * 64)
        for bad in ([3, 2, 1], [1, 1, 2], [], [-1, 2]):
            path.write_text(json.dumps(dict(ids=bad)))
            fakes.raises(ValueError, load_shortlist, path)


def test_readout_and_mode_options():
    prefix = tuple(range(1000, 1100))
    bf16 = fakes.tiny_gru(bf16_readout=True)
    chain, first_tokens = bf16.propose(prefix)
    assert bf16.weight.dtype == torch.bfloat16 and len(chain) == 4 and len(set(first_tokens)) == 64
    fakes.raises(ValueError, fakes.tiny_gru, mode="exact", cuda_graph=True)     # a graph needs the kept-state path
    fakes.raises(ValueError, fakes.tiny_gru, mode="window")
    on_cpu = fakes.tiny_gru(mode="stream", cuda_graph=True)                     # no graph on the CPU, the same tokens
    assert on_cpu.graph is None and on_cpu.propose(prefix) == fakes.tiny_gru(mode="stream").propose(prefix)
    assert on_cpu.graph_self_check() is None and on_cpu.capture_batch_graphs(range(2, 9)) == []
    assert on_cpu.late_captures == 0


# ---- several requests per pass --------------------------------------------------------------------------------------
def test_propose_batch_equals_propose_as_requests_join_and_leave():
    checked = 0
    for mode in ("block", "stream"):
        for shortlist in (None, SHORTLIST):
            batched, one_by_one, single = (fakes.tiny_gru(mode=mode, shortlist=shortlist) for _ in range(3))
            rows_run = []                               # rows of every stacked forward of ``batched``
            chain_batch = batched._chain_batch
            batched._chain_batch = lambda y, h, keep: rows_run.append(y.shape[0]) or chain_batch(y, h, keep)
            rng = random.Random(1)
            responses = {k: random_response(rng, rng.randrange(70, 160)) for k in range(12)}
            waiting, running, position, sizes = list(responses), [], {}, set()
            while waiting or running:
                while waiting and len(running) < 8 and (not running or rng.random() < 0.5):     # requests join
                    key = waiting.pop(0)
                    running.append(key)
                    position[key] = rng.randrange(1, 4)
                step = [k for k in running if rng.random() < 0.85] or running[:1]       # some requests skip a pass
                rng.shuffle(step)
                items = [(f"request-{k}", responses[k][:position[k]]) for k in step]
                sizes.add(len(items))
                drafts = batched.propose_batch(items)
                assert drafts == one_by_one.propose_batch(items, batched=False), (mode, step)
                for (key, prefix), draft in zip(items, drafts):
                    assert draft == single.propose(prefix) == fakes.gru_from_scratch(batched, prefix), (mode, key)
                    checked += 1
                for k in step:                                          # accepted tokens and the extra token
                    position[k] += rng.choice((1, 2, 3, 5, 8, 16))
                for k in list(running):                                 # requests leave
                    if position[k] > len(responses[k]):
                        running.remove(k)
                        batched.forget(f"request-{k}")
                        one_by_one.forget(f"request-{k}")
            assert not batched._states and not one_by_one._states
            assert max(rows_run) == max(sizes) == 8 and len(sizes) >= 5, (rows_run, sizes)
    assert checked > 600, checked


def test_block_starts_inside_batched_chains():
    batched, single = fakes.tiny_gru(mode="block"), fakes.tiny_gru(mode="block")
    rng = random.Random(2)
    responses = [random_response(rng, 200) for _ in range(6)]
    lengths = [61, 62, 63, 64, 125, 128]        # a block starts inside the chain at depth 3, 2, 1, never, 3, never
    for step in range(5):                       # then one more token per pass: the block starts move through the rows
        items = [(row, responses[row][:length + step]) for row, length in enumerate(lengths)]
        for (_, prefix), draft in zip(items, batched.propose_batch(items)):
            assert draft == single.propose(prefix) == fakes.gru_from_scratch(batched, prefix), len(prefix)


def test_every_request_keeps_its_own_state():
    rng = random.Random(3)
    shared = random_response(rng, 40)
    a, b = shared + random_response(rng, 60), shared + random_response(rng, 60)
    for mode in ("block", "stream"):
        gru = fakes.tiny_gru(mode=mode)
        for p in (10, 40, 41, 45, 70, 99):      # equal tokens up to 40, different ones after
            for key, response in (("a", a), ("b", b)):
                drafts = gru.propose_batch([(key, response[:p]), ("other", b[:max(1, p - 7)])])
                assert drafts[0] == fakes.gru_from_scratch(gru, response[:p]), (mode, key, p)
        gru.forget("a")
        assert "a" not in gru._states
        assert gru.propose_batch([("a", a[:80]), ("b", b[:80])]) == [fakes.gru_from_scratch(gru, a[:80]),
                                                                    fakes.gru_from_scratch(gru, b[:80])]
        gru.max_kept_states = 3                 # the least recently used state goes; its request is read again
        responses = [random_response(rng, 90) for _ in range(5)]
        for p in (5, 20, 33, 64, 65, 90):
            items = [(f"request-{j}", response[:p]) for j, response in enumerate(responses)]
            assert gru.propose_batch(items) == [fakes.gru_from_scratch(gru, prefix) for _, prefix in items]
            assert len(gru._states) <= 3
        gru.propose(a[:50])                     # the state that ``propose`` keeps is not touched by ``propose_batch``
        kept = gru._block
        gru.propose_batch([("x", b[:30]), ("y", a[:70])])
        assert gru._block is kept and gru.propose(a[:52]) == fakes.gru_from_scratch(gru, a[:52])


def test_propose_batch_edge_cases():
    gru = fakes.tiny_gru(mode="stream")
    assert gru.propose_batch([]) == []
    fakes.raises(ValueError, gru.propose_batch, [("k", (1001, 1002)), ("k", (1001,))])       # one item per request
    items = [("e", ()), ("f", (1001, 1002, 1003))]          # a request before its first output token
    assert gru.propose_batch(items) == [gru.propose(()), gru.propose((1001, 1002, 1003))]
    exact, single = fakes.tiny_gru(mode="exact"), fakes.tiny_gru(mode="exact")
    response = random_response(random.Random(4), 150)
    items = [(j, response[:p]) for j, p in enumerate((1, 30, 64, 65, 149))]
    assert exact.propose_batch(items) == [single.propose(prefix) for _, prefix in items]


# ---- the trained files ----------------------------------------------------------------------------------------------
def test_trained_gru_drafters_load_and_draft():
    for path in fakes.CONFIGS:
        config = load_config(path)
        if not Path(config.student.path).exists():
            fakes.skip(f"{path.name}: {Path(config.student.path).name} is not downloaded")
            continue
        drafter = Drafter.from_config(path, device="cpu")       # checks every file against its checksum
        gru, shortlist = drafter.student, set(load_shortlist(config.shortlist.path))
        assert gru.mode == config.student_mode and len(gru.ids) == len(shortlist)
        rng = random.Random(7)
        response = tuple(rng.choice(sorted(shortlist)) for _ in range(80))
        call = drafter.begin_call("ep", CallParams(max_tokens=2048, stop_ids=config.stop_token_ids), prompt_len=100)
        for p in (1, 2, 17, 64, 80):
            chain, first_tokens = gru.propose(response[:p])
            assert len(chain) == config.chain_length and len(set(first_tokens)) == config.num_alternatives
            assert chain[0] == first_tokens[0] and set(chain) | set(first_tokens) <= shortlist
            draft = drafter.propose(call, response[:p])
            fakes.check_tree(draft)
            assert draft.n_valid == 16 and len(draft.accept(chain)) == 5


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
