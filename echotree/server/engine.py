"""The vLLM engine behind the server. One thread owns the engine and runs every request through it.

HTTP threads hand requests over with ``submit`` (and ``cancel``) and wait on the returned ``Job``. The engine
thread (``serve``)

* renders each chat request with vLLM's own chat pre-processing, so prompts and sampling settings are the
  ones a stock vLLM server would use;
* names the request to the EchoTree worker (its episode and prompt) right after vLLM assigns the request id
  and before the request reaches the scheduler;
* steps the engine while requests are active: an engine started with ``max_num_seqs = B`` verifies the
  speculation trees of up to ``B`` requests in one forward pass;
* commits each finished response to its episode's history, which later calls of the episode draft from.

Speculative trials (EchoWait's early inference) are chat requests that carry a token:

* a trial cancelled while it runs is aborted in the engine, and the tokens it produced so far are kept as
  the episode's recycled draft, offered first to the episode's next request;
* a trial that finishes is *held*: its response is returned, but it joins the episode's history only when
  the episode's next request arrives (the client kept it), and is recycled as a draft instead if its token
  is cancelled first.

Requests without an episode are one-off: they are served with EchoTree, and their response is not kept.
"""
import base64
import collections
import io
import itertools
import threading
import time

from ..drafter.request import unsupported


class ServingError(RuntimeError):
    """The engine can no longer be trusted to serve; the server stops."""


class RequestError(ValueError):
    """A request the server does not serve (HTTP 400); the engine is untouched."""


class Job:
    """One request on its way through the engine. ``wait`` blocks until ``result`` or ``error`` is set."""

    def __init__(self, body=None, episode=None, speculative=None, call=None):
        self.body, self.episode, self.speculative, self.call = body, episode, speculative, call
        self.result, self.error = None, None
        self._done = threading.Event()
        # engine thread only
        self.key = None                 # the episode key given to the worker
        self.one_off = episode is None
        self.external = self.request_id = None
        self.params = self.prompt_token_ids = None
        self.started = None

    def finish(self, result=None, error=None):
        self.result, self.error = result, error
        self._done.set()

    def wait(self, timeout=None):
        return self._done.wait(timeout)


def request_metrics(output):
    """Prefill and decode seconds inside the engine, from the finished request's metrics (None if absent)."""
    m = getattr(output, "metrics", None)
    values = {k: getattr(m, k, None) for k in ("scheduled_ts", "first_token_ts", "last_token_ts")}
    if any(type(v) not in (int, float) for v in values.values()):
        return dict(prefill_s=None, decode_s=None)
    return dict(prefill_s=values["first_token_ts"] - values["scheduled_ts"],
                decode_s=values["last_token_ts"] - values["first_token_ts"])


def synthetic_screenshot(width=1920, height=1080):
    """A PNG data URL of a plain synthetic screen, for the start-up warm-up."""
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (width, height), (240, 240, 240))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width, 28], fill=(40, 40, 40))
    for i in range(6):
        x = 80 + i * 300
        draw.rectangle([x, 160, x + 220, 300], outline=(90, 90, 90), width=3)
        draw.text((x + 20, 220), f"Item {i + 1}", fill=(20, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class EchoTreeEngine:
    MAX_CANCELLED = 4096        # remembered cancel tokens (a cancel may arrive before or after its trial)
    MAX_HELD = 32               # finished trials that wait for their client; beyond it the oldest is committed

    def __init__(self, config, *, rendezvous_path=None):
        self.config = config
        from ..vllm.engine import engine_kwargs, patch_file_rendezvous
        if config.get("rendezvous", "file") == "file" and rendezvous_path is not None:
            patch_file_rendezvous(rendezvous_path)
        from vllm import LLM
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.entrypoints.utils import get_max_tokens
        from vllm.renderers import merge_kwargs
        from vllm.utils.mistral import is_mistral_tokenizer
        self.Request, self.get_max_tokens = ChatCompletionRequest, get_max_tokens
        self.merge_kwargs, self.is_mistral = merge_kwargs, is_mistral_tokenizer
        self.kwargs = engine_kwargs(config)
        self.max_num_seqs = int(self.kwargs.get("max_num_seqs", 1))
        self.llm = LLM(**engine_kwargs(config))
        self.model_config = mc = self.llm.llm_engine.model_config
        self.model_path, self.max_model_len = str(mc.model), mc.max_model_len
        self.defaults = mc.get_diff_sampling_param()
        self.override_max_tokens = (self.defaults.get("max_tokens") if mc.generation_config not in ("auto", "vllm")
                                    else getattr(mc, "override_generation_config", {}).get("max_new_tokens"))
        self.effective = self.rpc("echotree_effective")
        self.check_effective(self.effective)
        if self.max_num_seqs > 1:               # the batched GRU drafter's CUDA graphs against their eager paths
            differing = self.rpc("echotree_student_graph_check")
            if differing and any(differing.values()):
                raise ServingError(f"the GRU drafter's batched graphs differ from their eager paths: {differing}")
        self._lock = threading.Lock()
        self._queue = collections.deque()       # submitted jobs, in arrival order
        self._cancel_requests = []              # tokens cancelled since the engine thread last looked
        self._wake = threading.Event()
        self._one_off = itertools.count(1)
        self.current = None                     # the job vLLM is naming right now (engine thread)
        self.active = {}                        # external request id -> Job, in the engine
        self.held = {}                          # episode key -> dict(token, request_id): finished trials
        self.cancelled = collections.OrderedDict()
        self.fatal = None
        self.served = 0
        self._hook_request_ids(self.llm.llm_engine.input_processor)
        self.warmup_rows = self.warmup()

    # ---- engine plumbing ---------------------------------------------------------------------------------
    def rpc(self, name, *args):
        result = self.llm.llm_engine.model_executor.collective_rpc(name, args=args)
        if len(result) != 1:
            raise ServingError("exactly one in-process worker expected")
        return result[0]

    def check_effective(self, e):
        """The engine vLLM built must be the one EchoTree's worker verifies trees on."""
        engine = self.config["engine"]
        expected = dict(max_model_len=engine["max_model_len"], max_num_seqs=self.max_num_seqs, async_scheduling=False,
                        distributed_executor_backend="uni", runner_cls="EchoTreeModelRunner")
        bad = {k: (e.get(k), v) for k, v in expected.items() if e.get(k) != v}
        layers = e["decoder_attention"]
        if not layers or any(x["cls"] != "EchoTreeAttentionImpl" or x["fa_version"] != 2 or not x["split_ok"]
                             for x in layers):
            bad["decoder_attention"] = layers
        if "FULL_AND_PIECEWISE" not in e["graph_mode"]:
            bad["graph_mode"] = e["graph_mode"]
        if self.max_num_seqs > 1:
            missing = [16 * b for b in range(1, self.max_num_seqs + 1) if 16 * b not in (e.get("capture_sizes") or [])]
            if missing:
                bad["capture_sizes"] = missing
        if e["drafter"]["open_calls"]:
            bad["drafter"] = e["drafter"]
        if bad:
            raise ServingError(f"effective engine settings differ from the configuration: {bad}")

    def _hook_request_ids(self, processor):
        """Name each request to the worker right after vLLM assigns its id (before scheduling)."""
        original = processor.assign_request_id

        def assign(request):
            original(request)
            job, external, request_id = self.current, request.external_req_id, request.request_id
            if (job is None or not external or not request_id or external in self.active
                    or request.prompt_token_ids is None or request.sampling_params.max_tokens != job.params.max_tokens):
                raise ServingError("vLLM named a request the server did not submit")
            job.external, job.request_id = external, request_id
            self.rpc("echotree_begin", dict(request_id=request_id, external_request_id=external, episode=job.key,
                                            max_tokens=job.params.max_tokens,
                                            prompt_token_ids=list(request.prompt_token_ids)))
        processor.assign_request_id = assign

    # ---- thread-safe entry points ------------------------------------------------------------------------
    def submit(self, body, episode=None, speculative=None):
        """Queue a chat request; returns its ``Job``."""
        return self._enqueue(Job(body, episode, speculative))

    def call(self, fn):
        """Run ``fn()`` on the engine thread between steps; returns its ``Job``."""
        return self._enqueue(Job(call=fn))

    def _enqueue(self, job):
        with self._lock:
            if self.fatal is not None:
                job.finish(error=ServingError(f"the engine stopped: {self.fatal}"))
                return job
            self._queue.append(job)
        self._wake.set()
        return job

    def cancel(self, token):
        """Withdraw a speculative trial (running, finished or not yet started)."""
        with self._lock:
            self._cancel_requests.append(token)
        self._wake.set()

    # ---- the engine thread -------------------------------------------------------------------------------
    def serve(self, stop):
        """Run requests until ``stop`` is set. Any engine-side failure ends the loop and fails what is pending."""
        try:
            while not stop.is_set():
                progressed = self._withdraw()
                progressed |= self._admit()
                if self.active:
                    self._step()
                elif not progressed:
                    self._wake.wait(0.2)
                    self._wake.clear()
        except BaseException as exc:
            self._fail(exc)
            raise

    def _fail(self, exc):
        with self._lock:
            self.fatal = f"{type(exc).__name__}: {exc}"
            pending = list(self._queue)
            self._queue.clear()
        error = ServingError(f"the engine stopped: {self.fatal}")
        for job in pending + list(self.active.values()):
            job.finish(error=error)
        self.active.clear()

    def _admit(self):
        """Start queued jobs. A batch-one engine runs one request at a time; otherwise vLLM batches them."""
        started = False
        while True:
            room = self.max_num_seqs > 1 or not self.active
            with self._lock:
                job = None
                for i, queued in enumerate(self._queue):    # chat requests keep their arrival order
                    if queued.call is not None or room:
                        job = queued
                        del self._queue[i]
                        break
            if job is None:
                return started
            started = True
            try:
                if job.call is not None:
                    job.finish(result=job.call())
                    continue
                self._withdraw()                # a cancel that arrived before this request is acted on first
                self._start(job)
            except RequestError as exc:
                job.finish(error=exc)
            except BaseException as exc:        # the engine can no longer be trusted: this request fails with the rest
                job.finish(error=ServingError(f"the engine stopped: {type(exc).__name__}: {exc}"))
                raise

    def _start(self, job):
        token = job.speculative
        if token is not None and job.one_off:
            raise RequestError("a speculative request needs an episode")
        if token is not None and token in self.cancelled:        # withdrawn before it started
            job.finish(result=dict(cancelled=True, speculative=token, kept_tokens=0))
            return
        job.key = f"one-off/{next(self._one_off)}" if job.one_off else f"episode/{job.episode}"
        self._settle(job.key)
        try:
            inp, params = self.render(job.body)
        except RequestError:
            raise
        except Exception as exc:                # vLLM's own request validation and media loading
            raise RequestError(f"{type(exc).__name__}: {exc}") from exc
        job.params, job.prompt_token_ids = params, list(inp["prompt_token_ids"])
        job.started = time.perf_counter()
        self.current = job
        try:
            self.llm._add_request(inp, params, lora_request=self.llm._resolve_mm_lora(inp, None))
        except ValueError as exc:               # refused by vLLM (e.g. a prompt over the context)
            if job.external is not None:        # ... after it was named to the worker: take it back
                self.llm.llm_engine.abort_request([job.external])
                self.rpc("echotree_abort", job.request_id, False)
            raise RequestError(str(exc)) from exc
        finally:
            self.current = None
        if job.external is None:
            raise ServingError("vLLM accepted a request without naming it")
        self.active[job.external] = job

    def _settle(self, key):
        """The episode's held trial, before anything else touches the episode: kept, or recycled as a draft."""
        held = self.held.pop(key, None)
        if held is None:
            return None
        if held["token"] in self.cancelled:
            self.rpc("echotree_discard", held["request_id"], True)
            return "recycled"
        self.rpc("echotree_commit", held["request_id"])
        return "committed"

    def _withdraw(self):
        """Act on cancels: abort a running trial (its output becomes the recycled draft), recycle a held one."""
        with self._lock:
            tokens, self._cancel_requests = self._cancel_requests, []
        acted = False
        for token in tokens:
            self.cancelled[token] = True
            while len(self.cancelled) > self.MAX_CANCELLED:
                self.cancelled.popitem(last=False)
            for external, job in list(self.active.items()):
                if job.speculative == token:
                    self.llm.llm_engine.abort_request([external])
                    del self.active[external]
                    kept = self.rpc("echotree_abort", job.request_id, True)
                    job.finish(result=dict(cancelled=True, speculative=token, kept_tokens=kept))
                    acted = True
            for key, held in list(self.held.items()):
                if held["token"] == token:
                    self._settle(key)
                    acted = True
        return acted

    def _step(self):
        outputs = self.llm.llm_engine.step()
        for output in outputs:
            if output.finished and output.request_id in self.active:
                self._finished(output)
        if self.active and not outputs and not self.llm.llm_engine.has_unfinished_requests():
            raise ServingError(f"{len(self.active)} requests in flight but the engine has none")

    def _finished(self, output):
        job = self.active.pop(output.request_id)
        completion = output.outputs[0]
        ids = list(output.prompt_token_ids)
        tokens = list(completion.token_ids)
        if ids != job.prompt_token_ids:
            raise ServingError("prompt token ids changed inside the engine")
        if completion.finish_reason not in ("stop", "length") or not 0 < len(tokens) <= job.params.max_tokens:
            raise ServingError(f"unexpected finish: {completion.finish_reason!r}, {len(tokens)} tokens")
        returned = dict(request_id=job.request_id, external_request_id=output.request_id, finished=True,
                        prompt_token_ids=ids, token_ids=tokens, finish_reason=completion.finish_reason)
        if job.speculative is None:
            flush = self.rpc("echotree_flush", returned)
            if job.one_off:
                self.rpc("echotree_forget", job.key)
        else:                                   # the response waits for the client's decision (``_settle``)
            self._settle(job.key)
            flush = self.rpc("echotree_hold", returned)
            self.held[job.key] = dict(token=job.speculative, request_id=job.request_id)
            while len(self.held) > self.MAX_HELD:
                self._settle(next(iter(self.held)))
        passes = flush.get("passes", {})
        decode_passes = passes.get("tree", 0) + passes.get("chain", 0) + passes.get("plain", 0)
        stats = dict(request_metrics(output), server_s=time.perf_counter() - job.started,
                     decode_passes=decode_passes, tree_passes=passes.get("tree", 0),
                     chain_passes=passes.get("chain", 0), plain_passes=passes.get("plain", 0),
                     prefill_passes=passes.get("prefill", 0), drafting=not unsupported(job.params))
        self.served += 1
        job.finish(result=dict(text=completion.text, finish_reason=completion.finish_reason,
                               stop_reason=completion.stop_reason, prompt_token_ids=ids, token_ids=tokens,
                               cached_tokens=int(output.num_cached_tokens or 0), stats=stats,
                               held=job.speculative is not None))

    # ---- requests ----------------------------------------------------------------------------------------
    def render(self, body):
        """vLLM's chat pre-processing for one request: (engine input, sampling parameters)."""
        request = self.Request.model_validate(body)
        if request.stream or (request.n or 1) != 1 or request.logprobs or request.tools or request.response_format:
            raise RequestError("the server answers non-streaming chat completions with n = 1, without logprobs, "
                               "tools or response_format")
        renderer = self.llm.renderer
        mm = self.model_config.multimodal_config
        defaults = self.merge_kwargs({}, dict(tools=None, tokenize=self.is_mistral(renderer.tokenizer)))
        tok_params = request.build_tok_params(self.model_config)
        chat_params = request.build_chat_params(None, "auto").with_defaults(
            defaults, default_media_io_kwargs=(mm.media_io_kwargs if mm else None),
            default_mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None))
        extras = {k: v for k in ("mm_processor_kwargs", "cache_salt") if (v := getattr(request, k, None)) is not None}
        (_conversation,), (engine_input,) = renderer.render_chat([request.messages], chat_params, tok_params,
                                                                 prompt_extras=extras)
        inp = dict(engine_input)
        cap = request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
        max_tokens = self.get_max_tokens(self.max_model_len, cap, len(inp["prompt_token_ids"]), self.defaults,
                                         self.override_max_tokens)
        return inp, request.to_sampling_params(max_tokens, self.defaults)

    def _run(self, jobs):
        """Start-up only: run jobs to completion on the calling thread."""
        for job in jobs:
            self._start(job)
        while self.active:
            self._step()
        for job in jobs:
            if job.error is not None:
                raise job.error
        return [job.result for job in jobs]

    def warmup(self):
        """Compile every path before the first real request: two calls of one episode (the second drafts from
        the first), then, with ``max_num_seqs > 1``, one round of concurrent calls. Nothing of it is kept."""
        w = self.config.get("warmup") or {}
        calls = int(w.get("calls", 2))
        if calls <= 0:
            return []
        content = [dict(type="image_url", image_url=dict(url=synthetic_screenshot(*w.get("screen", (1920, 1080))))),
                   dict(type="text", text=w.get("prompt", "Describe this screen and list every item you see."))]
        body = dict(model=self.config["served_model_name"], messages=[dict(role="user", content=content)],
                    max_tokens=int(w.get("max_tokens", 128)), temperature=0)
        rows = []
        for _ in range(calls):
            (result,) = self._run([Job(dict(body), episode="warm-up")])
            rows.append(dict(tokens=len(result["token_ids"]), **result["stats"]))
        if self.max_num_seqs > 1:
            results = self._run([Job(dict(body), episode=f"warm-up-{i}") for i in range(self.max_num_seqs)])
            rows.extend(dict(tokens=len(r["token_ids"]), **r["stats"]) for r in results)
        self.rpc("echotree_reset")
        state = self.rpc("echotree_state")
        if state["open_calls"] or state["episodes"] or state["pending_identity"] or state["held"]:
            raise ServingError(f"drafter not clean after the warm-up: {state}")
        self.llm.reset_prefix_cache()
        self.llm.llm_engine.reset_encoder_cache()
        self.llm.reset_mm_cache()
        self.served = 0
        return rows

    def state(self):
        """Engine thread: what the worker and the server hold."""
        return dict(drafter=self.rpc("echotree_state"), active=len(self.active), held=len(self.held),
                    served=self.served, max_num_seqs=self.max_num_seqs)

    def forget(self, episode):
        """Engine thread: the task run ``episode`` is over. Its held trial is settled and its history dropped."""
        key = f"episode/{episode}"
        if any(job.key == key for job in self.active.values()):
            raise RequestError("the episode has a running request")
        self._settle(key)
        self.rpc("echotree_forget", key)
        return dict(forgotten=episode)

    def reset(self):
        """Engine thread, with no request running: forget every episode and clear the prefix, encoder and
        multimodal caches, so the next request starts from the state right after start-up."""
        if self.active:
            raise RequestError("requests are running")
        for key in list(self.held):
            self._settle(key)
        self.rpc("echotree_reset")
        self.llm.reset_prefix_cache()
        self.llm.llm_engine.reset_encoder_cache()
        self.llm.reset_mm_cache()
        return dict(reset=True)

    def close(self):
        """After ``serve`` returned: settle what is held, drop what is still running, stop the engine."""
        if self.llm is None:
            return
        try:
            if self.fatal is None:
                for external, job in list(self.active.items()):
                    self.llm.llm_engine.abort_request([external])
                    self.rpc("echotree_abort", job.request_id, False)
                    job.finish(error=ServingError("the server is shutting down"))
                self.active.clear()
                for key in list(self.held):
                    self._settle(key)
        finally:
            self.llm.llm_engine.engine_core.shutdown()
            self.llm = None
