"""The EchoTree drafter: one object per server, one ``Call`` per request.

Lifecycle::

    drafter = Drafter.from_config("path/to/drafter.yaml", device="cuda")
    drafter.begin_episode()                     # forget the responses of every episode
    call = drafter.begin_call("ep001", CallParams(max_tokens=2048, stop_ids={151644}), prompt_len=3287)
    draft = drafter.propose(call, output_tokens)   # every decoding step: TreeSpec | Chain | None
    drafter.finish_call(call, returned_tokens)     # the response joins the episode's intra-task history

An episode is one task run. Its intra-task history is the responses of its earlier calls (``memory.py``); a call
drafts from the snapshot taken when it begins.

Per decoding step (``Drafter.propose``), with ``remaining = max_tokens - len(output)`` (``max_model_len`` without
max_tokens) and ``context budget = max_model_len - (prompt_len + len(output)) - 1``:

1. Cut the output at the first stop token or at max_tokens. If the response has ended, or the request needs
   anything but plain decoding (``CallParams.draftable``), there is no draft.
2. If a full tree fits (remaining >= 16, context budget >= 15, no logprobs requested): the intra-task candidate
   tree (or None) is merged with the GRU drafter's chain (4 tokens by default) and its ranked alternative first
   tokens (64 by default) into the hybrid speculation tree of 15 draft nodes plus the root (``mix.py``).
3. Otherwise a shorter draft: a retrieval chain of at most min(15, context budget, remaining - 1) tokens, chosen
   with the pass costs, or no draft.

``Drafter(student=None)`` drafts from intra-task history only: step 2 returns the intra-task candidate tree
itself, padded with dummy nodes, or None.
``Drafter(..., student, use_echo=False)`` drafts with the GRU drafter only: no intra-task history is indexed,
step 2 is the GRU drafter's chain plus its alternatives, and step 3 drafts nothing.

Recycled draft (EchoWait's draft recycling): ``begin_call(..., resume=tokens)`` hands a call the output tokens of
a cancelled speculative trial of the same step (the same prompt up to its last screenshot). While the committed
output equals a prefix of that draft, steps 2 and 3 are replaced by a ``Chain`` of the draft's next tokens (at
most 15, the context budget and ``remaining - 1``), so one verification pass can accept up to 15 tokens. At the
first difference, or when the draft is used up, the call drafts as usual. The draft is cut at the response
boundary (``bounded_reply``) and never enters the episode store; a call that does not draft, or that has stop
strings, drops it. Two switches (config section ``resume``; ``Drafter(resume_chain=, resume_memory=)``):
``chain`` (default on) is the chain above; ``memory`` (default on) also makes the draft one more response of this
call's history snapshot, the most recent one, so that intra-task retrieval can pick its text up again after the
first difference. The store, and so every later call, holds only committed responses in both cases.
"""
import itertools
import time

import numpy as np

from .config import load_config
from .costs import CostTable
from .echo import build_candidate_pool, echo_chain, echo_tree
from .memory import EpisodeStore, MemoryIndex
from .mix import mix_spec
from .prior import load_static_table
from .request import CallParams, bounded_reply
from .student import StudentDrafter, student_options
from .tree import Chain


class Call:
    """One request: its parameters, its prompt length and the call-start snapshot of the intra-task history
    (``memory``).

    ``resume``: the recycled draft, i.e. the output tokens of a cancelled speculative trial of the same step
    (empty: none); ``resume_checked`` counts the committed tokens already found equal to it, -1 once the output
    has left the draft."""

    def __init__(self, call_id, episode, params, prompt_len, memory, resume=()):
        self.call_id, self.episode, self.params = call_id, episode, params
        self.prompt_len, self.memory = prompt_len, memory
        self.closed = False
        self.resume = tuple(resume)
        self.resume_checked = 0 if self.resume else -1


class Drafter:
    """Builds the draft of every verification pass and keeps the intra-task history of every episode.

    ``table``: the acceptance table (float64[NBIN]). ``base_cost`` / ``accept_cost``: the pass costs over the
    draft lengths 0..num_draft_tokens (``CostTable.prices``). ``student``: the GRU drafter (a ``StudentDrafter``)
    or None.
    """

    def __init__(self, table, base_cost, accept_cost, student=None, *, max_model_len=32768,
                 num_draft_tokens=15, dummy_token=0, echo_prefix_nodes=8,
                 max_episodes=64, max_episode_tokens=1 << 20, use_echo=True,
                 resume_chain=True, resume_memory=True):
        self.table = table
        self.base_cost = np.asarray(base_cost, np.float64)
        self.accept_cost = np.asarray(accept_cost, np.float64)
        if self.base_cost.shape != (num_draft_tokens + 1,) or self.accept_cost.shape != self.base_cost.shape:
            raise ValueError("prices must cover draft lengths 0..num_draft_tokens")
        self.student = student
        self.use_echo = use_echo
        self.resume_chain, self.resume_memory = bool(resume_chain), bool(resume_memory)
        self.max_model_len = max_model_len
        self.num_draft_tokens = num_draft_tokens
        self.dummy_token = dummy_token
        self.echo_prefix_nodes = echo_prefix_nodes
        self.store = EpisodeStore(max_episodes, max_episode_tokens)
        self._ids = itertools.count(1)
        self.last_student_seconds = 0.0   # propose_many: the GRU drafter's part of the last pass

    @classmethod
    def from_config(cls, config, *, device="cpu", use_student=None, verify=True):
        """Build from a drafter configuration (the path of its YAML file, or a ``DrafterConfig``).

        The artifact hashes are checked; ``verify=False`` skips the hashes of the smoothed acceptance table, of
        the GRU checkpoint and of the shortlist. ``use_student`` overrides the configuration's choice.
        """
        if not hasattr(config, "prior"):
            config = load_config(config)
        table = load_static_table(config.prior.path, sha256=config.prior.sha256,
                                  table_sha256_expected=config.prior_table_sha256 if verify else None,
                                  tokenizer_sha256=config.tokenizer_sha256)
        costs = CostTable.load(config.costs.path, sha256=config.costs.sha256)
        base, u = costs.prices(num_draft_tokens=config.num_draft_tokens)
        student = None
        if config.use_student if use_student is None else use_student:
            student = StudentDrafter(config.student.path, sha256=config.student.sha256 if verify else None,
                                     device=device, **student_options(config, verify=verify))
        return cls(table, base, u, student, max_model_len=config.max_model_len,
                   num_draft_tokens=config.num_draft_tokens, dummy_token=config.dummy_token,
                   echo_prefix_nodes=config.echo_prefix_nodes, max_episodes=config.max_episodes,
                   max_episode_tokens=config.max_episode_tokens, use_echo=config.use_echo,
                   resume_chain=config.resume_chain, resume_memory=config.resume_memory)

    # ---- intra-task history ------------------------------------------------------------
    def begin_episode(self):
        """Forget the responses of every episode."""
        self.store.reset(None)

    def reset(self, episode=None):
        """Forget one episode's responses (or all with ``None``)."""
        self.store.reset(episode)

    def begin_call(self, episode, params, *, prompt_len, task=None, resume=None):
        """Start a request; its intra-task history is the episode's responses completed before now.

        ``resume``: the recycled draft (the output tokens of a cancelled speculative trial of the same step),
        offered first (see the module docstring)."""
        if not isinstance(episode, str) or not episode:
            raise ValueError("a nonempty episode key is required")
        if not isinstance(params, CallParams):
            raise TypeError("params must be a CallParams")
        if type(prompt_len) is not int or prompt_len < 0:
            raise ValueError("prompt_len must be a nonnegative integer")
        draft = ()
        if resume:
            if not params.draftable or params.string_stop:
                draft = ()                           # such a call never drafts
            else:
                draft, _ = bounded_reply(resume, params)     # cut at the stop token or max_tokens; refuses ids < 0
        call_id = next(self._ids)
        replies = self.store.begin(call_id, episode, episode if task is None else task)
        try:
            source = tuple(replies) + (draft,) if draft and self.resume_memory else replies
            memory = MemoryIndex.from_replies(source) if self.use_echo else None
        except Exception:
            self.store.finish(call_id, episode, ())
            raise
        return Call(call_id, episode, params, prompt_len, memory, draft if self.resume_chain else ())

    def finish_call(self, call, output_tokens):
        """End a request with its returned tokens; a response that ended joins the intra-task history.

        Returns the committed response: the output up to and including the first stop token, or cut at
        max_tokens; empty if the response did not end (e.g. aborted, stop strings).
        """
        self._close(call)
        self.forget_call(call)
        reply, reason = bounded_reply(output_tokens, call.params)
        reply = reply if reason is not None else ()
        self.store.finish(call.call_id, call.episode, reply)
        return reply

    def abort_call(self, call):
        """End a request without adding anything to the intra-task history."""
        self._close(call)
        self.forget_call(call)
        self.store.finish(call.call_id, call.episode, ())

    def _close(self, call):
        if call.closed:
            raise RuntimeError("call already finished")
        call.closed = True

    # ---- drafting ----------------------------------------------------------------------
    def propose(self, call, output_tokens):
        """Draft for the next verification pass: ``TreeSpec``, ``Chain`` or ``None``.

        ``output_tokens`` are all output tokens committed so far (no prompt); drafting needs at least one.
        """
        if call.closed:
            raise RuntimeError("call already finished")
        prefix, reason = bounded_reply(output_tokens, call.params)
        if reason is not None or not call.params.draftable:
            return None
        k = self.num_draft_tokens
        max_tokens = call.params.max_tokens
        remaining = self.max_model_len if max_tokens is None else max_tokens - len(prefix)
        context_budget = self.max_model_len - (call.prompt_len + len(output_tokens)) - 1
        if call.resume_checked >= 0:
            chain = self._resume_chain(call, prefix, min(k, context_budget, remaining - 1))
            if chain is not None:
                return chain
        if context_budget >= k and remaining >= k + 1 and not call.params.logprobs:
            return self._tree(call, prefix)
        cap = min(k, context_budget, remaining - 1)
        if cap < 1 or not self.use_echo:
            return None
        pool = build_candidate_pool(prefix, call.memory)
        tokens = echo_chain(pool, self.table, self.base_cost, self.accept_cost, cap)
        return None if tokens is None else Chain(tokens)

    def _resume_chain(self, call, prefix, cap):
        """The recycled draft's next tokens as a chain while the output still equals the draft; else None."""
        n, draft, done = len(prefix), call.resume, call.resume_checked
        done = done if done <= n else 0              # an output never shrinks; if a caller's does, compare all of it
        if n >= len(draft) or tuple(prefix[done:]) != draft[done:n]:
            call.resume_checked = -1                 # left the draft (or used it up): draft as usual from here on
            return None
        call.resume_checked = n
        return Chain(draft[n:n + cap]) if cap >= 1 else None

    def _tree(self, call, prefix):
        """The full tree of step 2: the hybrid speculation tree, or the intra-task candidate tree alone when
        there is no GRU drafter."""
        if not len(prefix):
            raise ValueError("drafting requires a nonempty committed token prefix")
        k = self.num_draft_tokens
        root = prefix[-1]
        echo = None
        if self.use_echo:
            echo = echo_tree(build_candidate_pool(prefix, call.memory), root, self.table, k, self.dummy_token)
        if self.student is None:
            return echo
        chain, alternatives = self.student.propose(prefix)
        return mix_spec(echo, root, chain, alternatives, budget=k,
                        echo_prefix_nodes=self.echo_prefix_nodes, pad_to=k + 1)

    # ---- several requests per pass (max_num_seqs > 1) -------------------------------------------
    def propose_many(self, items, *, batched=True):
        """``propose`` for the requests of one pass: [(call, output_tokens)] -> (drafts, seconds).

        ``drafts[j]`` equals ``propose(*items[j])``. A request for which ``propose`` would build a hybrid tree
        gets its intra-task candidate tree here and its GRU proposal from one ``StudentDrafter.propose_batch``
        call for all such requests (each with its own kept state, keyed by the call id; ``batched=False`` runs
        the GRU drafter request by request instead); each remaining request is ``propose`` itself. ``seconds`` is
        the wall time of the whole pass (retrieval, GRU drafter, merging and the GRU drafter's host sync); the
        GRU drafter's part alone is kept in ``last_student_seconds``.
        """
        start = time.perf_counter()
        ids = [call.call_id for call, _ in items]
        if len(set(ids)) != len(ids):
            raise ValueError("propose_many needs one item per call")
        drafts, trees = [None] * len(items), []
        k = self.num_draft_tokens
        for j, (call, output_tokens) in enumerate(items):
            if call.resume_checked >= 0:          # a recycled draft is offered first, exactly as ``propose`` does
                chain = self._resume_step(call, output_tokens)
                if chain is not None:
                    drafts[j] = chain
                    continue
            plan = self._student_tree_plan(call, output_tokens)
            if plan is None:
                drafts[j] = self.propose(call, output_tokens)
                continue
            prefix, root = plan
            echo = None
            if self.use_echo:
                echo = echo_tree(build_candidate_pool(prefix, call.memory), root, self.table, k, self.dummy_token)
            trees.append((j, call, prefix, root, echo))
        self.last_student_seconds = 0.0
        if trees:
            student_start = time.perf_counter()
            outs = self.student.propose_batch([(call.call_id, prefix) for _, call, prefix, _, _ in trees],
                                              batched=batched)
            self.last_student_seconds = time.perf_counter() - student_start
            for (j, _, _, root, echo), (chain, alternatives) in zip(trees, outs):
                drafts[j] = mix_spec(echo, root, chain, alternatives, budget=k,
                                     echo_prefix_nodes=self.echo_prefix_nodes, pad_to=k + 1)
        return drafts, time.perf_counter() - start

    def _student_tree_plan(self, call, output_tokens):
        """(prefix, root) when ``propose`` would build a hybrid tree with the GRU drafter for this request, else
        None."""
        if call.closed:
            raise RuntimeError("call already finished")
        if self.student is None:
            return None
        prefix, reason = bounded_reply(output_tokens, call.params)
        if reason is not None or not call.params.draftable:
            return None
        k = self.num_draft_tokens
        max_tokens = call.params.max_tokens
        remaining = self.max_model_len if max_tokens is None else max_tokens - len(prefix)
        context_budget = self.max_model_len - (call.prompt_len + len(output_tokens)) - 1
        if context_budget >= k and remaining >= k + 1 and not call.params.logprobs:
            if not len(prefix):
                raise ValueError("drafting requires a nonempty committed token prefix")
            return prefix, prefix[-1]
        return None

    def _resume_step(self, call, output_tokens):
        """The recycled-draft chain ``propose`` would return for this request now (same bookkeeping), else None."""
        if call.closed:
            raise RuntimeError("call already finished")
        prefix, reason = bounded_reply(output_tokens, call.params)
        if reason is not None or not call.params.draftable:
            return None
        k = self.num_draft_tokens
        max_tokens = call.params.max_tokens
        remaining = self.max_model_len if max_tokens is None else max_tokens - len(prefix)
        context_budget = self.max_model_len - (call.prompt_len + len(output_tokens)) - 1
        return self._resume_chain(call, prefix, min(k, context_budget, remaining - 1))

    def forget_call(self, call):
        """Drop the GRU state that ``StudentDrafter.propose_batch`` kept for ``call`` (``finish_call`` and
        ``abort_call`` do it too)."""
        if self.student is not None and hasattr(self.student, "forget"):
            self.student.forget(call.call_id)
