"""Helpers shared by the test files: synthetic drafts, a tiny GRU drafter, and stand-ins for the parts of vLLM's
model runner that EchoTree's verification code touches. Everything here runs on the CPU.
"""
import contextlib
import functools
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIGS = (ROOT / "configs" / "drafter-opencua-7b.yaml", ROOT / "configs" / "drafter-gui-owl-7b.yaml")
STOP = 151644                    # a stop token id
TINY_VOCAB = 4096                # vocabulary of the tiny GRU drafters: their tests use token ids below it
torch.set_num_threads(1)         # the tests compute on tiny tensors, where one thread is the fastest
# Synthetic pass costs: a 16-position verification pass costs a little more than a 1-position pass.
BASE_COST = [1.1] + [1.13] * 15
ACCEPT_COST = [1e-4] * 16


def raises(error, fn, *args, **kwargs):
    """Call ``fn`` and return the exception it must raise."""
    try:
        fn(*args, **kwargs)
    except error as exc:
        return exc
    raise AssertionError(f"{error.__name__} not raised")


def skip(reason):
    """Leave the running test out (a file that is not downloaded, for example): a skip under pytest, a printed
    note when the file runs as a script."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f"skipped: {reason}")


@contextlib.contextmanager
def environment(**values):
    """Set environment variables for a block (None: unset) and restore them afterwards."""
    saved = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(value)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# ---- drafts ---------------------------------------------------------------------------------------------------------
def random_tree(rng, rows=16, real=None, root=None):
    """A random draft tree in BFS order with ``real`` real nodes (default: 1..rows-1), padded to ``rows`` rows.
    Its drafted tokens are 1000..1060. Some trees are bushy and some are close to a single path."""
    from echotree.drafter import make_tree_spec
    real = rng.randint(1, rows - 1) if real is None else real
    root = rng.randint(10, 500) if root is None else root
    deep = rng.choice((0.0, 0.5, 0.9))                  # how often a node continues the node drafted before it
    drafted, parents, depths, children = [], [], [], set()
    for i in range(real):
        parent = i if rng.random() < deep else rng.randint(0, i)        # 0 = the root, j = the j-th drafted node
        while True:
            token = rng.randint(1000, 1060)
            if (parent, token) not in children:
                break
        children.add((parent, token))
        drafted.append(token)
        parents.append(parent)
        depths.append(1 if parent == 0 else depths[parent - 1] + 1)
    return make_tree_spec(root, drafted, parents, depths, pad_to=rows)


def model_top1(spec, rng):
    """One target token per tree row, as a stand-in target model would give them: after a row's root path the model
    continues with one of the row's drafted children (more or less often, by the call) or with a token that no
    child drafts. Where the tree has padding rows, that token is sometimes the padding token 0 itself."""
    follow = rng.choice((0.5, 0.8, 0.97))
    top1 = []
    for row in range(len(spec.tok)):
        children = [i for i in range(1, spec.n_valid) if spec.parent[i] == row]
        if children and rng.random() < follow:
            top1.append(spec.tok[rng.choice(children)])
        elif spec.n_valid < len(spec.tok) and rng.random() < 0.3:
            top1.append(0)
        else:
            top1.append(rng.randint(5000, 5100))
    return top1


def sequential_decode(spec, top1):
    """The tokens that token-by-token decoding emits when ``top1[i]`` is the target's next token after the root path
    of node i: decoding goes on while the emitted tokens are a root path of the tree, so every emitted token but the
    last was drafted, and the last one is the target's own next token after them."""
    model = {}
    for node in range(spec.n_valid):
        path, at = [], node
        while at:
            path.append(spec.tok[at])
            at = spec.parent[at]
        model[tuple(reversed(path))] = int(top1[node])
    context, emitted = (), []
    while context in model:
        emitted.append(model[context])
        context += (emitted[-1],)
    return tuple(emitted)


def check_tree(spec, rows=16):
    """The invariants of a draft tree: the root first, parents before children, rows ordered by depth, ancestor masks,
    distinct children, and padding rows (token 0 under the root) that accept nothing."""
    assert len(spec.tok) == rows and 1 <= spec.n_valid <= rows
    assert (spec.parent[0], spec.depth[0], spec.anc[0]) == (-1, 0, 1)
    for i in range(1, rows):
        parent = spec.parent[i]
        assert 0 <= parent < i and spec.depth[i] == spec.depth[parent] + 1
        mask, node = 1 << i, i
        while node:
            node = spec.parent[node]
            mask |= 1 << node
        assert spec.anc[i] == mask
    real = range(1, spec.n_valid)
    assert list(spec.depth[:spec.n_valid]) == sorted(spec.depth[:spec.n_valid])
    assert all(spec.acc_tok[i] == spec.tok[i] for i in real)
    assert len({(spec.parent[i], spec.tok[i]) for i in real}) == len(real)
    for i in range(spec.n_valid, rows):
        assert (spec.tok[i], spec.parent[i], spec.depth[i], spec.acc_tok[i]) == (0, 0, 1, -1)


# ---- drafters -------------------------------------------------------------------------------------------------------
def acceptance_table(rate=0.9):
    """An acceptance-rate table in which every candidate node is accepted with the same probability."""
    from echotree.drafter import bins
    return np.full(bins.NBIN, rate, dtype=np.float64)


def tiny_gru_state(width=32, layers=2, vocab=TINY_VOCAB, seed=0):
    """The parameters of a random GRU drafter (the same for the same seed), with a random output bias."""
    from echotree.drafter.student import Student
    torch.manual_seed(seed)
    state = Student(width, layers, vocab).state_dict()
    state["bias"] = torch.randn(vocab)
    return state


def tiny_gru(*, width=32, layers=2, vocab=TINY_VOCAB, seed=0, suffix=".pt", **options):
    """A random GRU drafter over the token ids below ``vocab``, in float64, loaded from a checkpoint file.

    In float64 the scores of the batched, the kept-state and the from-scratch computations differ far less than any
    two tokens' scores, so the three rank the tokens identically."""
    from echotree.drafter.student import StudentDrafter
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"gru{suffix}"
        save_checkpoint(tiny_gru_state(width, layers, vocab, seed), path)
        drafter = StudentDrafter(path, **{"empty_context_token": 1, **options})
    drafter.model.double()
    if drafter.ids is not None:
        drafter.weight, drafter.bias = drafter.weight.double(), drafter.bias.double()
    return drafter


def save_checkpoint(state, path):
    """Write GRU parameters as ``.safetensors`` or as a ``torch.save`` file, by the file name."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import save_file
        save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(path))
    else:
        torch.save({"state_dict": state}, path)


def gru_from_scratch(drafter, prefix):
    """The GRU drafter's chain and ranked first tokens when every depth reads the context of the drafter's
    mode again from a zero state."""
    window = drafter.context_window
    tokens, chain, alternatives = list(prefix), [], ()

    def token_ids(selected):                # readout positions -> token ids (the readout may cover a shortlist)
        return (selected if drafter.ids is None else drafter.ids[selected]).tolist()
    with torch.no_grad():
        for depth in range(drafter.chain_length):
            n = len(prefix) + depth
            start = {"exact": max(n - window, 0), "block": window * ((n - 1) // window), "stream": 0}[drafter.mode]
            context = tokens[start:n] if prefix else tokens[-window:]
            h = drafter.model.features(torch.tensor([context or [drafter.empty_context_token]]))[:, -1, :]
            logits = h @ drafter.weight.T + drafter.bias
            if depth == 0:
                alternatives = tuple(token_ids(torch.topk(logits, drafter.num_alternatives, -1).indices[0]))
            chain.append(token_ids(logits.argmax(-1))[0])
            tokens.append(chain[-1])
    return tuple(chain), alternatives


def tiny_drafter_config(folder, **gru):
    """Write a drafter configuration into ``folder`` that names the acceptance rates and pass costs of the first
    configuration in ``configs/``, a tiny GRU drafter and a tiny shortlist, each with its checksum. ``gru``: more
    keys of the ``gru`` section. Returns (path of the YAML file, its document)."""
    shipped = yaml.safe_load(CONFIGS[0].read_text())
    artifacts = {name: {**shipped["artifacts"][name],
                        "path": str((CONFIGS[0].parent / shipped["artifacts"][name]["path"]).resolve())}
                 for name in ("acceptance_rates", "pass_costs")}
    folder = Path(folder)
    save_checkpoint(tiny_gru_state(), folder / "gru.safetensors")
    (folder / "shortlist.json").write_text(json.dumps(dict(ids=list(range(1000, 1600, 3)))))
    for name, file in (("gru", "gru.safetensors"), ("shortlist", "shortlist.json")):
        artifacts[name] = dict(path=file, sha256=hashlib.sha256((folder / file).read_bytes()).hexdigest())
    doc = dict(version=1, target=shipped["target"], gru=dict(mode="stream", empty_context_token=1, **gru),
               artifacts=artifacts)
    (folder / "drafter.yaml").write_text(yaml.safe_dump(doc))
    return folder / "drafter.yaml", doc


def make_drafter(gru=None, **options):
    """A ``Drafter`` on synthetic acceptance rates (0.9 for every candidate node) and pass costs, with ``gru`` as
    its GRU drafter (None: it drafts from intra-task history only)."""
    from echotree.drafter import Drafter
    return Drafter(acceptance_table(), BASE_COST, ACCEPT_COST, gru, **options)


def call_params(max_tokens=2048, **fields):
    """The drafter's view of a plain greedy request that ends at ``STOP`` or after ``max_tokens`` tokens."""
    from echotree.drafter import CallParams
    return CallParams(max_tokens=max_tokens, stop_ids={STOP}, **fields)


def commit(drafter, episode, response, max_tokens=2048):
    """Serve one request of ``episode`` whose response is ``response``; returns what joined the history."""
    call = drafter.begin_call(episode, call_params(max_tokens), prompt_len=100)
    return drafter.finish_call(call, response)


# ---- stand-ins for vLLM's model runner ------------------------------------------------------------------------------
def greedy_params(**overrides):
    """The ``SamplingParams`` fields that the verification checks read, for a plain greedy request."""
    values = dict(temperature=0.0, logprobs=None, prompt_logprobs=None, min_tokens=0, stop=[], logit_bias=None,
                  structured_outputs=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def builtin_processor(name, **fields):
    """A logits processor that looks like vLLM's built-in ``name`` (by module and class name)."""
    cls = type(name, (), {})
    cls.__module__ = "vllm.v1.sample.logits_processor.builtin"
    processor = cls()
    vars(processor).update(fields)
    return processor


def sampling_metadata(processors=(), **overrides):
    """vLLM's ``SamplingMetadata`` of a step in which every request decodes greedily."""
    values = dict(all_greedy=True, max_num_logprobs=None, no_penalties=True, allowed_token_ids_mask=None,
                  bad_words_token_ids={}, logitsprocs=SimpleNamespace(non_argmax_invariant=list(processors)))
    values.update(overrides)
    return SimpleNamespace(**values)


def logits_for(top1):
    """float32 logits [len(top1), vocabulary] whose largest entry in row i is at ``top1[i]``."""
    logits = torch.zeros((len(top1), max(top1) + 1), dtype=torch.float32)
    logits[torch.arange(len(top1)), torch.tensor(top1)] = 1.0
    return logits


def position_buffer(rows):
    """A stand-in for vLLM's CPU/GPU buffer pair: the ``cpu`` tensor, its ``np`` view and the ``gpu`` copy."""
    cpu = torch.tensor(rows, dtype=torch.int64)
    return SimpleNamespace(cpu=cpu, np=cpu.numpy(), gpu=cpu.clone())


def step_runner(rows, *, max_num_seqs=1, prefilling=(), params=None, metadata=None, mrope_delta=None):
    """What tree verification reads of vLLM's model runner in one step.

    ``rows``: one dict per scheduled request with ``rid``, ``tokens`` (its scheduled input ids: the last sampled
    token, then the drafts), ``ctx`` (the position of the first of them) and ``slots`` (the KV slots of its
    tokens). Requests in ``prefilling`` still compute their prompt. ``params``: sampling parameters per request id
    (default: plain greedy). ``mrope_delta``: the model reads three-row M-RoPE positions, offset by this delta.
    """
    runner = SimpleNamespace(device=torch.device("cpu"), use_async_scheduling=False, uses_mrope=False,
                             uses_xdrope_dim=0)
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[object()])
    runner.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    tokens = [token for row in rows for token in row["tokens"]]
    positions = [row["ctx"] + i for row in rows for i in range(len(row["tokens"]))]
    slots = [slot for row in rows for slot in row["slots"]]
    slots += [0] * max(0, 16 - len(slots))
    runner.input_ids = SimpleNamespace(cpu=torch.tensor(tokens + [0] * 4, dtype=torch.int32))
    runner.positions = torch.tensor(positions + [0] * 4, dtype=torch.int64)       # vLLM's sequential positions
    params = params or {}
    runner.requests = {row["rid"]: SimpleNamespace(sampling_params=params.get(row["rid"]) or greedy_params())
                       for row in rows}
    prompts = [min(row["ctx"], 300) for row in rows]
    computed = [prompt - 1 if row["rid"] in prefilling else row["ctx"] for row, prompt in zip(rows, prompts)]
    runner.input_batch = SimpleNamespace(
        req_ids=[row["rid"] for row in rows], sampling_metadata=metadata or sampling_metadata(),
        num_computed_tokens_cpu=np.array(computed, dtype=np.int32),
        num_prompt_tokens=np.array(prompts, dtype=np.int32),
        block_table=[SimpleNamespace(slot_mapping=SimpleNamespace(gpu=torch.tensor(slots, dtype=torch.int64)))])
    if mrope_delta is not None:
        runner.uses_mrope = True
        row = [mrope_delta + position for position in positions] + [-7] * 4
        runner.mrope_positions = position_buffer([row, row, row])
    return runner


def scheduler_output(rows):
    """vLLM's scheduler output of the step: the drafts scheduled for each request."""
    return SimpleNamespace(scheduled_spec_decode_tokens={row["rid"]: list(row["tokens"][1:]) for row in rows
                                                         if len(row["tokens"]) > 1})


def make_verifier(runner):
    """A ``TreeVerifier`` for ``runner`` with a fresh tree stage (a process has one verifier)."""
    from echotree.vllm.attention import TREE_STAGE
    from echotree.vllm.runner import TreeVerifier
    TREE_STAGE.__init__()
    return TreeVerifier(runner)


def decoder_layers(caches, split_ok=True):
    """Stand-ins for the model's decoder attention layers, one per KV cache in ``caches``."""
    from vllm.v1.attention.backend import AttentionType
    from echotree.vllm.attention import EchoTreeAttentionImpl
    layers = {}
    for number, cache in enumerate(caches):
        impl = object.__new__(EchoTreeAttentionImpl)
        impl.attn_type, impl._split_ok = AttentionType.DECODER, split_ok
        layers[f"model.layers.{number}.self_attn.attn"] = SimpleNamespace(impl=impl, kv_cache=cache)
    return layers


@contextlib.contextmanager
def cpu_verification(caches, layers=None):
    """Let a ``TreeVerifier`` run on the CPU: vLLM's layer lookup returns stand-in decoder layers over ``caches``
    (or ``layers``), and the KV compaction kernels run on CPU tensors under the Triton interpreter."""
    import vllm.config
    from echotree.vllm import batch, kernels, runner
    saved = vllm.config.get_layers_from_vllm_config, runner.compact_kv, batch.compact_kv_batch
    found = decoder_layers(caches) if layers is None else layers
    vllm.config.get_layers_from_vllm_config = lambda vllm_config, layer_type: found
    runner.compact_kv = functools.partial(kernels.compact_kv, device_type="cpu")
    batch.compact_kv_batch = functools.partial(saved[2], device_type="cpu")
    try:
        yield
    finally:
        vllm.config.get_layers_from_vllm_config, runner.compact_kv, batch.compact_kv_batch = saved


def moved_cache(cache, slots, path):
    """The KV cache [2, blocks, block_size, heads, dim] after the accepted nodes moved next to the context: for
    k = 1..accepted, slot ``slots[k]`` holds what slot ``slots[path[k]]`` held."""
    block = cache.shape[2]
    out = cache.clone()
    for k in range(1, len(path)):
        source, target = slots[path[k]], slots[k]
        out[:, target // block, target % block] = cache[:, source // block, source % block]
    return out


# ---- stand-ins around the proposer ----------------------------------------------------------------------------------
def engine_config(max_num_seqs=1, **overrides):
    """The fields of vLLM's engine configuration that EchoTree reads."""
    values = dict(num_speculative_tokens=15, method="ngram", max_model_len=32768, async_scheduling=False,
                  eos_token_id=STOP)
    values.update(overrides)
    return SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=values["num_speculative_tokens"],
                                           method=values["method"]),
        model_config=SimpleNamespace(max_model_len=values["max_model_len"],
                                     hf_config=SimpleNamespace(eos_token_id=values["eos_token_id"])),
        scheduler_config=SimpleNamespace(async_scheduling=values["async_scheduling"], max_num_seqs=max_num_seqs))


def sampling_params(max_tokens=2048, temperature=0.0, **fields):
    """A request's vLLM ``SamplingParams``."""
    from vllm import SamplingParams
    return SamplingParams(temperature=temperature, max_tokens=max_tokens, **fields)


class ProposerRunner:
    """What the proposer reads of vLLM's model runner: the request states, the input batch and the tree verifier
    (here a recorder of the offered trees)."""

    def __init__(self, vllm_config):
        self.vllm_config, self.use_async_scheduling = vllm_config, False
        self.requests, self.offers, self.cleared = {}, {}, []
        self.tree_verifier = SimpleNamespace(offer=self.offers.__setitem__, clear_request=self.cleared.append,
                                             take_passes=lambda request_id: dict(tree=0), batch_steps={})
        self.input_batch = SimpleNamespace(req_ids=[], num_prompt_tokens=np.zeros(0, dtype=np.int64))

    def step(self, rows, prefilling=()):
        """The runner's state after a step, and the arguments vLLM then gives ``propose``: the sampled tokens per
        request (none for a request in ``prefilling``), the lengths, and the token buffer.
        ``rows``: [(request id, output tokens so far)] in batch order."""
        prompts = [self.requests[request_id].num_prompt_tokens for request_id, _ in rows]
        token_ids = np.zeros((len(rows), max(p + len(output) for p, (_, output) in zip(prompts, rows)) + 1), np.int64)
        for i, ((request_id, output), prompt) in enumerate(zip(rows, prompts)):
            token_ids[i, prompt:prompt + len(output)] = output
            self.requests[request_id].output_token_ids = list(output)
        self.input_batch = SimpleNamespace(req_ids=[request_id for request_id, _ in rows],
                                           num_prompt_tokens=np.array(prompts, dtype=np.int64))
        self.offers.clear()
        sampled = [[] if request_id in prefilling else [int(output[-1])] for request_id, output in rows]
        return sampled, np.array([p + len(output) for p, (_, output) in zip(prompts, rows)]), token_ids


def make_proposer(max_num_seqs=1, config=None, **engine):
    """An ``EchoTreeProposer`` bound to a ``ProposerRunner``; returns both. ``config``: the drafter configuration
    (default: the first one in ``configs/``; the proposer loads its GRU drafter only in ``attach_student``)."""
    from echotree.vllm.engine import DRAFTER_CONFIG_ENV
    from echotree.vllm.proposer import EchoTreeProposer
    vllm_config = engine_config(max_num_seqs, **engine)
    with environment(**{DRAFTER_CONFIG_ENV: str(CONFIGS[0] if config is None else config)}):
        proposer = EchoTreeProposer(vllm_config)
    runner = ProposerRunner(vllm_config)
    proposer.bind_runner(runner)
    return proposer, runner


def identity(request_id, episode, *, prompt=(1, 2, 3), max_tokens=64, **fields):
    """What the server tells the proposer about a request before vLLM schedules it."""
    return dict(request_id=request_id, external_request_id=f"external-{request_id}", episode=episode,
                max_tokens=max_tokens, prompt_token_ids=list(prompt), **fields)


def schedule(proposer, runner, request_id, *, prompt=(1, 2, 3), params=None, output=()):
    """vLLM schedules a named request for the first time and keeps its state."""
    params = sampling_params(64) if params is None else params
    proposer.on_scheduled([SimpleNamespace(req_id=request_id, sampling_params=params, prompt_token_ids=list(prompt))])
    runner.requests[request_id] = SimpleNamespace(num_prompt_tokens=len(prompt), output_token_ids=list(output),
                                                  sampling_params=params)


def open_request(proposer, runner, request_id, episode, *, prompt=(1, 2, 3), params=None, output=(), **fields):
    """Name a request for the proposer and let vLLM schedule it."""
    params = sampling_params(64) if params is None else params
    proposer.begin(identity(request_id, episode, prompt=prompt, max_tokens=params.max_tokens, **fields))
    schedule(proposer, runner, request_id, prompt=prompt, params=params, output=output)


def returned(request_id, token_ids, finish_reason="stop", prompt=(1, 2, 3)):
    """What the server reports of a finished request."""
    return dict(request_id=request_id, external_request_id=f"external-{request_id}", finished=True,
                prompt_token_ids=list(prompt), token_ids=list(token_ids), finish_reason=finish_reason)


class ScriptedDrafter:
    """Stands in for ``Drafter`` inside a proposer: the requests of an episode get the draft scripted for it,
    ``drafts[episode]`` (a tree, a chain, None, or a function of the request and its output)."""

    def __init__(self, drafts):
        self.drafts, self.began, self.finished, self.aborted, self.forgotten = dict(drafts), [], [], [], []
        self.student, self.store, self.batched, self.last_student_seconds = None, {}, [], 0.0

    def begin_call(self, episode, params, *, prompt_len, task=None, resume=None):
        call = SimpleNamespace(episode=episode, params=params, prompt_len=prompt_len, resume=resume,
                               call_id=len(self.began) + 1)
        self.began.append(call)
        return call

    def propose(self, call, output):
        draft = self.drafts.get(call.episode)
        return draft(call, output) if callable(draft) else draft

    def propose_many(self, items, *, batched=True):
        self.batched.append(batched)
        return [self.propose(call, output) for call, output in items], 0.0

    def finish_call(self, call, output):
        self.finished.append(call)
        return tuple(output)

    def abort_call(self, call):
        self.aborted.append(call)

    def begin_episode(self):
        self.forgotten.append(None)

    def reset(self, episode=None):
        self.forgotten.append(episode)
