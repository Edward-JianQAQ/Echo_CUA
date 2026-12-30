"""The GRU drafter: drafting from cross-task history (the code calls it the "student").

A small next-token predictor, trained offline on the model's own trajectories on other tasks and only read here
(no gradients, ``eval`` mode). Per decoding step it proposes a greedy continuation chain and ranked alternative
first tokens, which ``mix.py`` merges with the intra-task candidate tree.

Architecture (``Student``): a token embedding (vocabulary x width), a GRU (hidden size = width), LayerNorm, and logits
``h @ embedding.T + bias`` (the output layer is tied to the input embedding and has its own bias). Width and
depth are read from the checkpoint; the GRU drafter of the paper has two layers and hidden size 512. The network
reads only tokens of the current response, the committed ones and its own chain so far (no prompt, no
screenshots).

``StudentDrafter.propose(prefix)`` returns a greedy chain of ``chain_length`` (4) tokens and the
``num_alternatives`` (64) highest-scoring first tokens in rank order; ``propose_batch`` does the same for the
requests of one pass (an engine with ``max_num_seqs > 1``), every request with its own GRU state. The options of
``StudentDrafter`` change which tokens are drafted, never what is accepted: the target model accepts a draft
token only if it matches its own output.
"""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

VOCAB = 152064                           # default vocabulary size (Qwen2 / Qwen2.5); a checkpoint brings its own
WIDTH = 512                              # default hidden size of ``Student``; a checkpoint brings its own width
MODES = ("exact", "block", "stream")
MAX_KEPT_STATES = 1024                   # the most per-key states ``propose_batch`` keeps


class Student(nn.Module):
    """Embedding -> GRU -> LayerNorm; ``StudentDrafter`` scores the output against the embedding matrix."""

    def __init__(self, width=WIDTH, layers=2, vocab=VOCAB):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.rnn = nn.GRU(width, width, num_layers=layers, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.bias = nn.Parameter(torch.zeros(vocab))

    def features(self, tokens):
        """LayerNorm of the GRU outputs for token ids [batch, length]: [batch, length, width]."""
        return self.norm(self.rnn(self.embedding(tokens))[0])


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_shortlist(path, sha256=None):
    """Token ids from a JSON file ``{"ids": [...]}``: sorted, unique and nonnegative. ``StudentDrafter`` checks
    them against the vocabulary of its checkpoint."""
    if sha256 is not None and file_sha256(path) != sha256:
        raise ValueError(f"GRU drafter shortlist SHA256 mismatch: {path}")
    ids = json.loads(Path(path).read_text())["ids"]
    if ids != sorted(set(ids)) or not ids or ids[0] < 0:
        raise ValueError("shortlist ids must be sorted, unique and nonnegative")
    return ids


def load_state_dict(path):
    """The GRU's parameters from a ``.safetensors`` file, or from a ``torch.save({"state_dict": ...})`` file."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def student_options(config, *, verify=True):
    """StudentDrafter keyword arguments (besides checkpoint, sha256, device) of a ``DrafterConfig``."""
    shortlist = None
    if config.shortlist is not None:
        shortlist = load_shortlist(config.shortlist.path, config.shortlist.sha256 if verify else None)
    return dict(chain_length=config.chain_length, num_alternatives=config.num_alternatives,
                context_window=config.context_window, empty_context_token=config.empty_context_token,
                mode=config.student_mode, shortlist=shortlist, bf16_readout=config.student_bf16_readout,
                cuda_graph=config.student_cuda_graph)


class StudentDrafter:
    """The GRU drafter at inference time: ``propose`` for one request, ``propose_batch`` for several (see the
    module docstring)."""

    def __init__(self, checkpoint, *, sha256=None, device="cpu", chain_length=4,
                 num_alternatives=64, context_window=64, empty_context_token=151643,
                 mode="exact", shortlist=None, bf16_readout=False, cuda_graph=False):
        if sha256 is not None and file_sha256(checkpoint) != sha256:
            raise ValueError(f"GRU drafter checkpoint SHA256 mismatch: {checkpoint}")
        if mode not in MODES:
            raise ValueError(f"GRU drafter mode must be one of {MODES}")
        self.device = torch.device(device)
        self.chain_length = chain_length
        self.num_alternatives = num_alternatives
        self.context_window = context_window
        self.empty_context_token = empty_context_token
        self.mode = mode
        state = load_state_dict(checkpoint)
        layers = sum(1 for name in state if name.startswith("rnn.weight_ih_l"))
        vocab, width = state["embedding.weight"].shape
        if shortlist is not None and max(shortlist) >= vocab:
            raise ValueError("shortlist ids must be inside the checkpoint's vocabulary")
        self.model = Student(width, layers, vocab).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.weight = self.model.embedding.weight
        self.bias = self.model.bias
        self.ids = None
        if shortlist is not None:
            self.ids = torch.tensor(list(shortlist), dtype=torch.long, device=self.device)
            self.weight, self.bias = self.weight[self.ids].contiguous(), self.bias[self.ids].contiguous()
        self.bf16_readout = bf16_readout
        if bf16_readout:
            self.weight = self.weight.to(torch.bfloat16).contiguous()
        self._block = None         # (block start, committed tokens fed since it, GRU state, last output)
        self.graph = None
        if cuda_graph and mode == "exact":
            raise ValueError("cuda_graph needs mode 'block' or 'stream'")
        self.cuda_graph = bool(cuda_graph)
        self._states = OrderedDict()   # propose_batch: caller key -> that request's ``_block`` (LRU order)
        self.max_kept_states = MAX_KEPT_STATES
        self._batch_graphs = {}        # propose_batch: batch size -> captured graph and its buffers
        self.late_captures = 0         # batch sizes first captured inside propose_batch (not up front)
        if cuda_graph and self.device.type == "cuda":    # on the CPU the eager path gives the same tokens
            self._capture()

    # ---- exact drafting --------------------------------------------------------------------
    @torch.no_grad()
    def _hidden(self, context):
        """The network's output at the last position (1 x width) after reading the last ``context_window``
        tokens of ``context`` (``empty_context_token`` alone when it is empty)."""
        context = tuple(context[-self.context_window:]) if len(context) else (self.empty_context_token,)
        ids = torch.tensor([context], dtype=torch.long, device=self.device)
        return self.model.features(ids)[:, -1, :].contiguous()

    def _logits(self, h):
        """Scores of the output layer for the rows ``h``."""
        if self.bf16_readout:
            return torch.nn.functional.linear(h.to(torch.bfloat16), self.weight).float() + self.bias
        return h @ self.weight.T + self.bias

    def _token_ids(self, selected):
        """Positions of the output layer -> token ids (the identity without a shortlist)."""
        return self.ids[selected] if self.ids is not None else selected

    @torch.no_grad()
    def propose(self, prefix):
        """Return (greedy chain of ``chain_length`` tokens, ``num_alternatives`` depth-1 tokens in rank order)
        for the committed tokens ``prefix`` of the current response. An empty prefix takes the exact path in
        every mode."""
        prefix = tuple(prefix)
        if self.mode != "exact" and prefix:
            return self._propose_block(prefix)
        chain, alternatives = [], ()
        for depth in range(self.chain_length):
            h = self._hidden(prefix + tuple(chain))
            logits = self._logits(h)
            if depth == 0:
                # argmax and top-k leave the device together: one host sync.
                selected = torch.cat((logits.argmax(-1, keepdim=True),
                                      torch.topk(logits, self.num_alternatives, -1).indices), dim=1)
                selected = self._token_ids(selected).cpu().tolist()[0]
                top, alternatives = selected[0], tuple(selected[1:])
            else:
                top = self._token_ids(logits.argmax(-1)).cpu().tolist()[0]
            chain.append(int(top))
        return tuple(chain), alternatives

    # ---- block / stream drafting ------------------------------------------------------------
    def _block_start(self, n):
        """First position of the block that holds position ``n - 1`` (the context of token ``n``)."""
        if self.mode == "stream":
            return 0
        return self.context_window * ((n - 1) // self.context_window)

    def _run(self, ids, h=None):
        """Feed token ids [b, length] from the state ``h`` (None: the zero state); returns (the network's output
        at the last position, the new state)."""
        out, h = self.model.rnn(self.model.embedding(ids), h)
        return self.model.norm(out[:, -1, :]), h

    def _committed(self, prefix):
        """(GRU state, last output) after ``prefix``, feeding only the tokens not fed before.

        The kept state is used when it belongs to the same block and its tokens are a prefix of what the block
        holds now; otherwise the block is read from its start.
        """
        start = self._block_start(len(prefix))
        kept = self._block
        if kept is not None and kept[0] == start and prefix[start:start + len(kept[1])] == kept[1]:
            new, h, y = prefix[start + len(kept[1]):], kept[2], kept[3]
        else:
            new, h, y = prefix[start:], None, None
        if new:
            y, h = self._run(torch.tensor([new], dtype=torch.long, device=self.device), h)
        self._block = (start, prefix[start:], h, y)
        return h, y

    def _chain(self, y, h, first_position):
        """Root top-1 / top-k from ``y``, then greedy depths; a block start inside the chain resets the state.

        Returns one row of token ids: the first chain token, the ``num_alternatives`` alternatives, then the
        chain tokens of the later depths (``_unpack`` splits it).
        """
        logits = self._logits(y)
        first = self._token_ids(logits.argmax(-1, keepdim=True))
        alternatives = self._token_ids(torch.topk(logits, self.num_alternatives, -1).indices)
        chain = [first]                    # token ids (the GRU reads token ids, not shortlist positions)
        for depth in range(1, self.chain_length):
            n = first_position + depth
            if self._block_start(n) != self._block_start(n - 1):    # token n - 1 opens a new block
                h = None
            y, h = self._run(chain[-1].view(1, 1), h)
            chain.append(self._token_ids(self._logits(y).argmax(-1, keepdim=True)))
        return torch.cat([first.view(-1), alternatives.view(-1)] + [t.view(-1) for t in chain[1:]])

    def _unpack(self, selected):
        """A ``_chain`` row as (chain, alternatives)."""
        k = self.num_alternatives
        return (selected[0],) + tuple(selected[1 + k:]), tuple(selected[1:1 + k])

    def _propose_block(self, prefix):
        h, y = self._committed(prefix)
        L = len(prefix)
        if self.graph is not None and self._block_start(L + self.chain_length - 1) == self._block_start(L):
            with torch.cuda.device(self.device):         # the graph runs on this device's current stream
                self._graph_y.copy_(y)
                self._graph_h.copy_(h)
                self.graph.replay()
                self._graph_host.copy_(self._graph_out)  # synchronous: the one host sync of the pass
            return self._unpack(self._graph_host.tolist())
        return self._unpack(self._chain(y, h, L).cpu().tolist())

    def _capture(self):
        with torch.cuda.device(self.device):             # the stream and the graph live on the GRU drafter's GPU
            self._capture_on_device()

    def _capture_on_device(self):
        width, layers = self.model.embedding.weight.shape[1], self.model.rnn.num_layers
        self._graph_y = torch.zeros(1, width, device=self.device)
        self._graph_h = torch.zeros(layers, 1, width, device=self.device)
        position = self.context_window + 1    # any position whose chain stays inside one block
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(3):
                self._chain(self._graph_y, self._graph_h, position)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        # capture on the warmed stream: its cuBLAS workspace exists before the capture starts
        with torch.no_grad(), torch.cuda.graph(self.graph, stream=side):
            self._graph_out = self._chain(self._graph_y, self._graph_h, position)
        self._graph_host = torch.empty(self._graph_out.shape, dtype=self._graph_out.dtype, pin_memory=True)

    # ---- several requests per pass (max_num_seqs > 1) ---------------------------------------------
    def forget(self, key):
        """Drop the committed state kept for ``key`` (its request finished)."""
        self._states.pop(key, None)

    @torch.no_grad()
    def propose_batch(self, items, *, batched=True):
        """``propose`` for several requests: [(key, prefix)] -> [(chain, alternatives)] in the same order.

        ``key`` names one live request (any hashable, e.g. the drafter's call id); the GRU state after its
        committed tokens is kept between passes. Each output is what ``propose(prefix)`` computes for that
        request. On a GPU the batched output layer may round differently, which can change which tokens are
        drafted, never what verification accepts. A single request, or an empty prefix among the requests, is
        handled request by request.
        """
        items = [(key, tuple(prefix)) for key, prefix in items]
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError("propose_batch needs one item per key")
        if not items:
            return []
        own_state = self._block                  # propose's own kept state is not touched by propose_batch
        try:
            if not batched or self.mode == "exact" or len(items) == 1 or any(not p for _, p in items):
                return [self._propose_keyed(key, prefix) for key, prefix in items]
            ys, hs, resets = [], [], False
            keep = [[1.0] * len(items) for _ in range(max(self.chain_length - 1, 1))]
            for row, (key, prefix) in enumerate(items):
                self._block = self._states.pop(key, None)
                h, y = self._committed(prefix)    # the committed tokens: fed per request, as propose does
                self._keep(key, self._block)
                ys.append(y)
                hs.append(h)
                for depth in range(1, self.chain_length):
                    n = len(prefix) + depth
                    if self._block_start(n) != self._block_start(n - 1):    # token n - 1 opens a new block
                        keep[depth - 1][row] = 0.0
                        resets = True
            b = len(items)
            y, h = torch.cat(ys, dim=0), torch.cat(hs, dim=1)
            keep = (torch.tensor(keep, dtype=y.dtype, device=self.device) if resets
                    else torch.ones((len(keep), b), dtype=y.dtype, device=self.device))
            if self.cuda_graph and self.device.type == "cuda":
                selected = self._replay_batch(y, h, keep)
            else:
                selected = self._chain_batch(y, h, keep).cpu().tolist()
            return [self._unpack(row) for row in selected]
        finally:
            self._block = own_state

    def _keep(self, key, state):
        self._states[key] = state             # most recently used last
        while len(self._states) > self.max_kept_states:
            self._states.popitem(last=False)

    def _propose_keyed(self, key, prefix):
        """``propose`` for one request with ``key``'s kept state swapped in (the caller restores ``_block``)."""
        self._block = self._states.pop(key, None)
        try:
            return self.propose(prefix)
        finally:
            self._keep(key, self._block)

    def _chain_batch(self, y, h, keep):
        """``_chain`` for b rows at once: [b, 1 + num_alternatives + chain_length - 1] token ids.

        ``keep[depth - 1]`` holds, per row, 0.0 where the state is reset before that depth (a block start) and
        1.0 elsewhere.
        """
        b = y.shape[0]
        logits = self._logits(y)
        first = self._token_ids(logits.argmax(-1, keepdim=True))
        alternatives = self._token_ids(torch.topk(logits, self.num_alternatives, -1).indices)
        chain = [first]
        for depth in range(1, self.chain_length):
            y, h = self._run(chain[-1].view(b, 1), h * keep[depth - 1].view(1, b, 1))
            chain.append(self._token_ids(self._logits(y).argmax(-1, keepdim=True)))
        return torch.cat([first, alternatives] + chain[1:], dim=1)

    def capture_batch_graphs(self, sizes):
        """Capture ``propose_batch``'s CUDA graphs for these batch sizes (>= 2) now; returns the captured sizes,
        or [] where no graph is used (CPU, or ``cuda_graph`` off). The vLLM proposer calls this with
        2..max_num_seqs when it attaches the GRU drafter, so that no capture happens during a ``propose`` call."""
        if not (self.cuda_graph and self.device.type == "cuda"):
            return []
        for b in sorted({int(x) for x in sizes if int(x) >= 2} - set(self._batch_graphs)):
            self._batch_graphs[b] = self._capture_batch(b)
        return sorted(self._batch_graphs)

    def _replay_batch(self, y, h, keep):
        """``_chain_batch`` through the captured graph of this batch size; returns the rows as lists."""
        b = y.shape[0]
        if b not in self._batch_graphs:      # a size not captured up front: capture it now (counted)
            self.late_captures += 1
            self._batch_graphs[b] = self._capture_batch(b)
        g = self._batch_graphs[b]
        with torch.cuda.device(self.device):
            g["y"].copy_(y)
            g["h"].copy_(h)
            g["keep"].copy_(keep)
            g["graph"].replay()
            g["host"].copy_(g["out"])                    # synchronous: the one host sync of the pass
        return g["host"].tolist()

    @torch.no_grad()
    def graph_self_check(self, trials=4, seed=0):
        """GPU self-check: each captured graph (the single-request graph as size 1, and every batch size) against
        its eager path on the same random states; a batch row's chain is reset at random depths (block starts).
        Returns {batch size: rows whose tokens differ}, all zeros when the graphs are right; None without graphs.
        """
        if self.device.type != "cuda" or self.graph is None:
            return None
        width, layers = self.model.embedding.weight.shape[1], self.model.rnn.num_layers
        dtype = self.model.embedding.weight.dtype
        gen = torch.Generator().manual_seed(seed)
        mismatches = {}
        for b in [1] + sorted(self._batch_graphs):
            bad = 0
            for _ in range(trials):
                y = torch.randn(b, width, generator=gen).to(self.device, dtype)
                h = torch.tanh(torch.randn(layers, b, width, generator=gen)).to(self.device, dtype)
                if b == 1:
                    eager = [self._chain(y, h, self.context_window + 1).cpu().tolist()]   # inside one block
                    with torch.cuda.device(self.device):
                        self._graph_y.copy_(y)
                        self._graph_h.copy_(h)
                        self.graph.replay()
                        self._graph_host.copy_(self._graph_out)
                    graph = [self._graph_host.tolist()]
                else:
                    keep = (torch.rand(max(self.chain_length - 1, 1), b, generator=gen) > 0.3).to(self.device, dtype)
                    eager = self._chain_batch(y, h, keep).cpu().tolist()
                    graph = self._replay_batch(y, h, keep)
                bad += sum(e != g for e, g in zip(eager, graph))
            mismatches[b] = bad
        return mismatches

    def _capture_batch(self, b):
        """One CUDA graph of ``_chain_batch`` for ``b`` rows (static y, h, keep buffers; output on the host)."""
        width, layers = self.model.embedding.weight.shape[1], self.model.rnn.num_layers
        dtype = self.model.embedding.weight.dtype
        with torch.no_grad(), torch.cuda.device(self.device):
            g = dict(y=torch.zeros(b, width, dtype=dtype, device=self.device),
                     h=torch.zeros(layers, b, width, dtype=dtype, device=self.device),
                     keep=torch.ones(max(self.chain_length - 1, 1), b, dtype=dtype, device=self.device))
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._chain_batch(g["y"], g["h"], g["keep"])
            torch.cuda.current_stream().wait_stream(side)
            g["graph"] = torch.cuda.CUDAGraph()
            # capture on the warmed stream: its cuBLAS workspace exists before the capture starts
            with torch.cuda.graph(g["graph"], stream=side):
                g["out"] = self._chain_batch(g["y"], g["h"], g["keep"])
            g["host"] = torch.empty(g["out"].shape, dtype=g["out"].dtype, pin_memory=True)
        return g
