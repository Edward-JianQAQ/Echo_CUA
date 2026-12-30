"""EchoTree as vLLM's CPU-side draft proposer: per-request lifecycle and the per-step draft.

vLLM 0.19 builds its CPU drafter with a function-local import of ``NgramProposer`` and calls
``propose(sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings)`` after the CPU bookkeeping of
each step. ``install()`` makes that import resolve to ``EchoTreeProposer`` before the runner is constructed.

Lifecycle of one request:

1. ``begin(identity)`` (worker RPC, sent by the server right after vLLM names the request and before it
   reaches the scheduler): the episode key and the request id.
2. ``on_scheduled`` (the runner's ``_update_states``, first schedule): ``Drafter.begin_call`` with the request's
   own sampling parameters takes the call-start snapshot of the episode's earlier responses.
3. ``propose`` every step: ``Drafter.propose`` gives a tree (offered to the runner), a chain, or nothing.
4. ``flush(returned)`` (worker RPC after the request finished): the returned token ids and finish reason must
   equal the runner's own output up to its stop token or length limit; then ``Drafter.finish_call`` adds the
   response to the episode's history.
5. ``on_finished`` (the runner's ``_update_states`` of the next step): vLLM drops the request.

``abort`` closes a request without adding anything to the history.

Speculative trials (EchoWait's early inference): the client starts a step's call on an early screenshot and
either keeps the response (the released screenshot has the same bytes) or cancels the trial.

* A trial that finished is ``hold``-ed instead of flushed: checked like a flush and closed for vLLM, but its
  response waits. ``commit`` adds it to the episode's history, exactly as a flush would have; ``discard``
  drops it.
* A trial cancelled while it runs is closed by ``abort(request_id, keep=True)``.
* ``discard(..., keep=True)`` and ``abort(..., keep=True)`` keep the trial's output tokens as the episode's
  recycled draft. The episode's next request takes it (``Drafter.begin_call(resume=...)``): it is offered
  first, as chains, for as long as the new output equals it. It is never stored in the episode's history (it
  serves the episode's next request only), and a later ``keep`` replaces it.

Several requests per pass (an engine with ``max_num_seqs > 1``; ``echotree.vllm.batch``): identities wait in a
map keyed by the request id (several requests may be named before the next schedule). ``propose`` drafts the
step's requests with one ``Drafter.propose_many`` call, in which every request keeps its own GRU state, and lays
the drafts out for one batched verification pass (``batch.pad_tree`` / ``batch.pad_chain`` /
``batch.main_path``; the layout never changes an emitted token).
"""
import importlib
import inspect

from . import batch as batch_ops
from ..drafter import CallParams, Chain, Drafter, bounded_reply
from ..drafter.config import load_config
from ..drafter.student import StudentDrafter, student_options

NUM_DRAFT_TOKENS = 15
MAX_MODEL_LEN = 32768
MAX_RECYCLED_DRAFTS = 1024      # recycled drafts kept for episodes that have not sent their next request yet


def model_eos_ids(hf_config):
    """EOS ids of the model's Hugging Face config (none, one or several)."""
    eos = getattr(hf_config, "eos_token_id", None)
    return set(eos if isinstance(eos, (tuple, list)) else () if eos is None else (int(eos),))


class EchoTreeProposer:
    """Stands in for ``NgramProposer`` (speculative method ``ngram``, k = 15)."""

    def __init__(self, vllm_config):
        from .engine import drafter_config_path
        k = int(vllm_config.speculative_config.num_speculative_tokens)
        if k != NUM_DRAFT_TOKENS or int(vllm_config.model_config.max_model_len) != MAX_MODEL_LEN:
            raise ValueError("EchoTree requires speculative k=15 and max_model_len=32768")
        self.config = load_config(drafter_config_path())
        if self.config.num_draft_tokens != k or self.config.max_model_len != MAX_MODEL_LEN:
            raise ValueError("drafter config differs from the engine's k / max_model_len")
        # CPU parts now; the GRU joins in attach_student, after the target model is on the GPU.
        self.drafter = Drafter.from_config(self.config, use_student=False)
        self.runner = None
        self.eos_ids = set()
        self.identity = None      # set by begin(), consumed by on_scheduled()
        self.calls = {}           # request id -> (identity, Call)
        self.finished_raw = {}    # request finished in vLLM before its flush -> raw output
        self.completed_calls = 0
        self.held = {}            # request id -> (identity, Call, raw output): finished trial, not yet committed
        self.resume = {}          # episode key -> output tokens of its last cancelled / discarded trial
        # several requests per pass (False for a max_num_seqs = 1 engine)
        self.batch = batch_ops.batch_mode(vllm_config)
        self.max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.student_graph_sizes = []   # batch sizes whose GRU graphs were captured at attach (2..max_num_seqs)
        self.identities = {}      # request id -> identity, set by begin(), consumed by on_scheduled()
        # one batched GRU forward per step (true) or the GRU request by request (false)
        self.student_batched = bool(getattr(self.config, "student_batched", True))

    # ---- set-up --------------------------------------------------------------------------
    def bind_runner(self, runner):
        if getattr(runner, "use_async_scheduling", False):
            raise RuntimeError("the EchoTree CPU drafter requires synchronous scheduling")
        self.runner = runner
        self.eos_ids = model_eos_ids(runner.vllm_config.model_config.hf_config)

    def load_model(self, *args, **kwargs):
        """Called by the runner after the target loads: compile the numba kernels (CPU only)."""
        scratch = Drafter(self.drafter.table, self.drafter.base_cost, self.drafter.accept_cost, None)
        replies = (tuple([1, 2, 3, 4] * 16) + (151644,),)
        call = scratch.begin_call("jit", CallParams(max_tokens=4096, stop_ids={151644}), prompt_len=8)
        scratch.finish_call(call, replies[0])
        for max_tokens in (4096, 70):          # tree, then the chain used near the length limit
            call = scratch.begin_call("jit", CallParams(max_tokens=max_tokens, stop_ids={151644}), prompt_len=8)
            scratch.propose(call, (1, 2, 3, 4) * 16)
            scratch.abort_call(call)

    def attach_student(self, device="cuda"):
        """Load the GRU drafter onto the GPU, after the target model."""
        if not self.config.use_student:
            return
        c = self.config
        self.drafter.student = StudentDrafter(c.student.path, sha256=c.student.sha256, device=device,
                                              **student_options(c))
        if self.batch and self.student_batched:     # every batch size this engine can draft, captured up front
            self.student_graph_sizes = self.drafter.student.capture_batch_graphs(range(2, self.max_num_seqs + 1))

    # ---- lifecycle -----------------------------------------------------------------------
    def begin(self, identity):
        if self.batch:
            return self._begin_batch(identity)
        if self.identity is not None or self.calls:
            raise RuntimeError("the previous request must be flushed before the next begins")
        if (not identity.get("request_id") or not isinstance(identity.get("episode"), str) or not identity["episode"]
                or type(identity.get("max_tokens")) is not int or not identity.get("prompt_token_ids")):
            raise ValueError("request id, episode key, max_tokens and prompt ids are required")
        if any(held[0]["episode"] == identity["episode"] for held in self.held.values()):
            raise RuntimeError("the episode's held reply must be committed or discarded before its next request")
        self.identity = dict(identity)

    def _begin_batch(self, identity):
        """Several requests per pass: any number of named-but-unscheduled requests, one identity per request id."""
        if (not identity.get("request_id") or not isinstance(identity.get("episode"), str) or not identity["episode"]
                or type(identity.get("max_tokens")) is not int or not identity.get("prompt_token_ids")):
            raise ValueError("request id, episode key, max_tokens and prompt ids are required")
        rid = identity["request_id"]
        if rid in self.identities or rid in self.calls:
            raise RuntimeError(f"request {rid} already has an EchoTree identity")
        if any(held[0]["episode"] == identity["episode"] for held in self.held.values()):
            raise RuntimeError("the episode's held reply must be committed or discarded before its next request")
        self.identities[rid] = dict(identity)

    def on_scheduled(self, new_requests):
        if self.batch:
            return self._on_scheduled_batch(new_requests)
        for request in new_requests:
            rid = request.req_id
            if rid in self.calls:
                continue
            identity = self.identity
            if identity is None or identity["request_id"] != rid:
                raise RuntimeError(f"request {rid} reached the scheduler without an EchoTree identity")
            params = request.sampling_params
            if list(request.prompt_token_ids) != list(identity["prompt_token_ids"]) or params.max_tokens != identity["max_tokens"]:
                raise RuntimeError("scheduled request differs from its identity (prompt or max_tokens)")
            call = self.drafter.begin_call(identity["episode"], CallParams.from_sampling_params(params, self.eos_ids),
                                           prompt_len=len(request.prompt_token_ids), task=identity.get("task"),
                                           resume=self.resume.pop(identity["episode"], None))
            self.calls[rid] = (identity, call)
            self.identity = None

    def _on_scheduled_batch(self, new_requests):
        for request in new_requests:
            rid = request.req_id
            if rid in self.calls:
                continue
            identity = self.identities.get(rid)
            if identity is None:
                raise RuntimeError(f"request {rid} reached the scheduler without an EchoTree identity")
            params = request.sampling_params
            if list(request.prompt_token_ids) != list(identity["prompt_token_ids"]) or params.max_tokens != identity["max_tokens"]:
                raise RuntimeError("scheduled request differs from its identity (prompt or max_tokens)")
            call = self.drafter.begin_call(identity["episode"], CallParams.from_sampling_params(params, self.eos_ids),
                                           prompt_len=len(request.prompt_token_ids), task=identity.get("task"),
                                           resume=self.resume.pop(identity["episode"], None))
            self.calls[rid] = (identity, call)
            del self.identities[rid]

    def on_finished(self, finished_ids):
        verifier = self.runner.tree_verifier
        for rid in finished_ids:
            verifier.clear_request(rid)
            state = self.runner.requests.get(rid)
            if rid in self.calls and state is not None:   # finished in vLLM before its flush: keep the raw output
                self.finished_raw[rid] = tuple(int(t) for t in state.output_token_ids)

    def _returned(self, returned, verb):
        """The open request a finished return belongs to, checked: (request id, identity, Call, raw output)."""
        rid = returned.get("request_id")
        if rid not in self.calls:
            raise ValueError(f"{verb} of an unknown request")
        identity, call = self.calls[rid]
        if (returned.get("external_request_id") != identity.get("external_request_id")
                or list(returned.get("prompt_token_ids") or ()) != list(identity["prompt_token_ids"])):
            raise ValueError("returned request owner/prompt differs from its identity")
        if returned.get("finished") is not True or returned.get("finish_reason") not in ("stop", "length"):
            raise ValueError("a finished stop/length return is required")
        ids = tuple(returned.get("token_ids") or ())
        if not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("returned token ids are required")
        if rid in self.finished_raw:
            raw = self.finished_raw.pop(rid)
        else:
            raw = tuple(int(t) for t in self.runner.requests[rid].output_token_ids)
        # a request with stop strings ends where vLLM's detokenizer says: it never drafts and is never committed
        if not call.params.string_stop and (ids, returned["finish_reason"]) != bounded_reply(raw, call.params):
            raise RuntimeError("returned ids/reason differ from the runner's EOS/max_tokens boundary")
        return rid, identity, call, raw

    def flush(self, returned):
        """Commit the response of the request ``returned['request_id']`` to its episode's history."""
        rid, identity, call, raw = self._returned(returned, "flush")
        committed = self.drafter.finish_call(call, raw)
        del self.calls[rid]
        self.runner.tree_verifier.clear_request(rid)
        self.completed_calls += 1
        return dict(completed_calls=self.completed_calls, committed_tokens=len(committed),
                    passes=self.runner.tree_verifier.take_passes(rid))

    def hold(self, returned):
        """A finished speculative trial: checked like a flush, closed for vLLM; its response waits for
        ``commit`` or ``discard``."""
        rid, identity, call, raw = self._returned(returned, "hold")
        del self.calls[rid]
        self.runner.tree_verifier.clear_request(rid)
        self.held[rid] = (identity, call, raw)
        return dict(held_tokens=len(bounded_reply(raw, call.params)[0]), passes=self.runner.tree_verifier.take_passes(rid))

    def commit(self, request_id):
        """The held response stands: it joins the episode's history, as a flush would have added it."""
        if request_id not in self.held:
            raise ValueError("commit of a request that is not held")
        identity, call, raw = self.held.pop(request_id)
        committed = self.drafter.finish_call(call, raw)
        self.completed_calls += 1
        return dict(completed_calls=self.completed_calls, committed_tokens=len(committed))

    def discard(self, request_id, keep=True):
        """Drop a held response without a commit; with ``keep`` it becomes the episode's recycled draft."""
        if request_id not in self.held:
            raise ValueError("discard of a request that is not held")
        identity, call, raw = self.held.pop(request_id)
        return dict(kept_tokens=self._close_without_commit(identity, call, raw, keep))

    def _close_without_commit(self, identity, call, raw, keep):
        tokens = bounded_reply(raw, call.params)[0] if keep and call.params.draftable else ()
        self.drafter.abort_call(call)
        if tokens or keep:
            self.resume.pop(identity["episode"], None)      # nothing produced: no stale draft of an older trial either
        if tokens:
            self.resume[identity["episode"]] = tokens       # the newest draft last
            while len(self.resume) > MAX_RECYCLED_DRAFTS:
                del self.resume[next(iter(self.resume))]
        return len(tokens)

    def abort(self, request_id=None, keep=False):
        """Close a request without adding anything to the history (a pending identity is dropped too).

        With ``keep`` (a speculative trial cancelled while it ran) the output tokens it produced so far become
        the episode's recycled draft. Returns the number of tokens kept."""
        if self.batch and request_id is None:
            raise RuntimeError("abort needs a request id when several requests share the engine")
        self.identity = None
        if self.batch:
            self.identities.pop(request_id, None)
        rids = list(self.calls) if request_id is None else [request_id]
        kept = 0
        for rid in rids:
            if rid in self.calls:
                identity, call = self.calls.pop(rid)
                raw = self.finished_raw.get(rid)
                if raw is None:
                    state = self.runner.requests.get(rid) if keep else None
                    raw = () if state is None else tuple(int(t) for t in state.output_token_ids)
                kept += self._close_without_commit(identity, call, raw, keep)
            self.finished_raw.pop(rid, None)
            self.runner.tree_verifier.clear_request(rid)
            self.runner.tree_verifier.take_passes(rid)
        return kept

    def reset(self):
        """Forget every episode's responses and recycled drafts."""
        if self.identity is not None or self.calls or self.held or self.identities:
            raise RuntimeError("cannot reset the episode memory while a request is open or held")
        self.resume.clear()
        self.drafter.begin_episode()

    def forget(self, episode):
        """Drop one episode that has no open or held request: its responses and its recycled draft."""
        self.resume.pop(episode, None)
        self.drafter.reset(episode)

    def state(self):
        out = dict(open_calls=len(self.calls), pending_identity=self.identity is not None or bool(self.identities),
                   episodes=len(self.drafter.store), completed_calls=self.completed_calls,
                   gru=self.drafter.student is not None, held=len(self.held), recycled_drafts=len(self.resume))
        if self.batch:
            out["batch"] = dict(self.runner.tree_verifier.batch_steps, gru_batched=self.student_batched,
                                gru_graph_sizes=self.student_graph_sizes,
                                gru_late_captures=getattr(self.drafter.student, "late_captures", None))
        return out

    # ---- vLLM interface ------------------------------------------------------------------
    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        """Drafts for the next pass: tree tokens in BFS order (tree offered to the runner), a chain, or []."""
        if self.batch:
            return self._propose_batch(sampled_token_ids, num_tokens_no_spec, token_ids_cpu)
        result = [[] for _ in sampled_token_ids]
        for i, rid, call, raw, _ in self._rows(sampled_token_ids, num_tokens_no_spec, token_ids_cpu):
            draft = self.drafter.propose(call, raw)
            if draft is None:
                continue
            if isinstance(draft, Chain):
                result[i] = list(draft.tokens)
            else:
                self.runner.tree_verifier.offer(rid, draft)
                result[i] = list(draft.tok[1:])
        return result

    def _rows(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu):
        """The step's decoding requests, checked against the runner's bookkeeping:
        [(batch row, request id, Call, output tokens so far, prompt + output length)]."""
        batch = self.runner.input_batch
        rows = []
        for i, sampled in enumerate(sampled_token_ids):
            if not sampled:
                continue  # chunked prefill / discarded row
            rid = batch.req_ids[i]
            state = self.runner.requests[rid]
            if rid not in self.calls:
                raise RuntimeError(f"request {rid} has no EchoTree call")
            _, call = self.calls[rid]
            prompt, total = int(batch.num_prompt_tokens[i]), int(num_tokens_no_spec[i])
            if state.num_prompt_tokens != prompt or call.prompt_len != prompt:
                raise RuntimeError("runner prompt lengths disagree")
            raw = tuple(int(t) for t in token_ids_cpu[i, prompt:total])
            if tuple(state.output_token_ids) != raw:
                raise RuntimeError("bookkeeping output/persistent batch disagree")
            rows.append((i, rid, call, raw, total))
        return rows

    def _propose_batch(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu):
        """``propose`` of an engine with several requests per pass: one ``Drafter.propose_many`` for the step,
        every draft padded to 15 tokens when the step has more than one request."""
        result = [[] for _ in sampled_token_ids]
        pad = len(sampled_token_ids) > 1
        rows = self._rows(sampled_token_ids, num_tokens_no_spec, token_ids_cpu)
        drafts = []
        if rows:                       # one pass for all requests, each with its own kept GRU state
            drafts, _ = self.drafter.propose_many([(call, raw) for _, _, call, raw, _ in rows],
                                                  batched=self.student_batched)
        dummy = self.config.dummy_token
        # the next step will carry a prefill chunk: main paths, unpadded
        mixed = batch_ops.predict_mixed(sampled_token_ids,
                                        [bounded_reply(raw, call.params)[1] is not None for _, _, call, raw, _ in rows])
        for (i, rid, call, raw, total), draft in zip(rows, drafts):
            if mixed:
                if draft is not None:
                    result[i] = list(draft.tokens) if isinstance(draft, Chain) else batch_ops.main_path(draft)
                continue
            room = pad and MAX_MODEL_LEN - total - 1 >= NUM_DRAFT_TOKENS      # padding stays inside the context
            if draft is None:
                if room and call.params.draftable and bounded_reply(raw, call.params)[1] is None:
                    result[i] = batch_ops.pad_chain((), NUM_DRAFT_TOKENS, dummy)
            elif isinstance(draft, Chain):
                result[i] = batch_ops.pad_chain(draft.tokens, NUM_DRAFT_TOKENS, dummy) if room else list(draft.tokens)
            else:
                if room:
                    draft = batch_ops.pad_tree(draft, NUM_DRAFT_TOKENS + 1, dummy)
                self.runner.tree_verifier.offer(rid, draft)
                result[i] = list(draft.tok[1:])
        return result


def install():
    """Make vLLM's function-local ``NgramProposer`` import resolve to EchoTreeProposer."""
    module = importlib.import_module("vllm.v1.spec_decode.ngram_proposer")
    if module.NgramProposer is EchoTreeProposer:
        return
    layout = lambda method: [(p.name, p.kind, p.default) for p in inspect.signature(method).parameters.values()]
    if layout(module.NgramProposer.propose) != layout(EchoTreeProposer.propose):
        raise RuntimeError("EchoTree requires vLLM 0.19.0: the n-gram proposer's interface differs")
    module.NgramProposer = EchoTreeProposer
