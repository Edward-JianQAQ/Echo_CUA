"""HTTP front-end of the EchoTree server: OpenAI-compatible chat completions plus the trial protocol.

  GET  /health                     200 while the engine serves
  GET  /v1/models                  the served model
  POST /v1/chat/completions        OpenAI chat completion (non-streaming, n = 1)
  POST /v1/echotree/cancel         {"speculative": "<token>"}: withdraw a speculative trial
  POST /v1/echotree/forget         {"episode": "<id>"}: the task run is over; drop its history
  POST /v1/echotree/reset          forget every episode and clear the caches (409 while requests run)
  GET  /v1/echotree/state          counters of the server and of the drafter

Optional headers of a chat request:

  X-EchoTree-Episode: <id>         the task run the call belongs to. EchoTree drafts from the earlier
                                   responses of the same episode; use a fresh id for every task run.
                                   A request without it is served on its own.
  X-EchoTree-Speculative: <token>  marks a speculative trial of EchoWait (needs an episode). A trial that is
                                   cancelled while it runs answers ``{"cancelled": true, "speculative": token,
                                   "kept_tokens": n}``; a trial that finishes answers like any chat request.

With an API key, every ``/v1`` path needs ``Authorization: Bearer <key>``, as in vLLM. Every chat response
carries an ``echotree`` object with the call's verification statistics (passes, engine seconds).

The front-end only parses and answers; requests run on the engine thread (``echotree.server.engine``), so a
fake engine with ``submit`` / ``cancel`` / ``call`` / ``state`` runs it on a CPU.
"""
import hmac
import http.server
import json
import os
from pathlib import Path
import re
import socketserver
import threading
import time
import uuid

from .engine import RequestError

EPISODE_HEADER = "X-EchoTree-Episode"
SPECULATIVE_HEADER = "X-EchoTree-Speculative"
IDENTIFIER = re.compile(r"[A-Za-z0-9._:/@+=-]{1,128}")
MAX_BODY = 128 * 1024 ** 2


def openai_response(model, text, finish_reason, stop_reason, prompt_tokens, completion_tokens, cached_tokens,
                    prompt_token_ids=None, token_ids=None):
    """The fields of vLLM 0.19's non-streaming ChatCompletionResponse (``prompt_tokens_details`` is filled only
    when some prompt tokens were prefix-cache hits)."""
    choice = dict(index=0, message=dict(role="assistant", content=text, refusal=None, annotations=None, audio=None,
                                        function_call=None, tool_calls=[], reasoning=None),
                  logprobs=None, finish_reason=finish_reason, stop_reason=stop_reason,
                  token_ids=None if token_ids is None else list(token_ids))
    usage = dict(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens + completion_tokens,
                 completion_tokens=completion_tokens,
                 prompt_tokens_details=dict(cached_tokens=cached_tokens) if cached_tokens else None)
    return dict(id="chatcmpl-" + uuid.uuid4().hex, object="chat.completion", created=int(time.time()), model=model,
                choices=[choice], service_tier=None, system_fingerprint=None, usage=usage, prompt_logprobs=None,
                prompt_token_ids=None if prompt_token_ids is None else list(prompt_token_ids), kv_transfer_params=None)


def error(status, message, kind="invalid_request_error"):
    return status, dict(error=dict(message=message, type=kind, code=status))


class App:
    """Request logic between the HTTP handler and the engine."""

    def __init__(self, engine, *, model_name, api_key=None, log_dir=None):
        self.engine, self.model_name, self.api_key = engine, model_name, api_key
        self.log_path = None
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.log_path = Path(log_dir) / "calls.jsonl"
        self._log_lock = threading.Lock()

    def authorized(self, path, header):
        if self.api_key is None or not path.startswith("/v1"):
            return True
        return hmac.compare_digest((header or "").encode("utf-8", "replace"), ("Bearer " + self.api_key).encode())

    def healthy(self):
        return getattr(self.engine, "fatal", None) is None

    def models(self):
        return dict(object="list", data=[dict(id=self.model_name, object="model", created=int(time.time()),
                                              owned_by="echotree", root=self.engine.model_path, parent=None,
                                              max_model_len=self.engine.max_model_len)])

    def state(self):
        return self.control(self.engine.state)

    def control(self, fn):
        """Run an engine call between steps: 200 with its result, 409 when the engine refuses it now."""
        job = self.engine.call(fn)
        job.wait()
        if job.error is not None:
            if isinstance(job.error, RequestError):
                return error(409, str(job.error))
            return error(500, str(job.error), "server_error")
        return 200, job.result

    def reset(self):
        return self.control(self.engine.reset)

    def forget(self, body):
        episode = body.get("episode") if isinstance(body, dict) else None
        if not isinstance(episode, str) or not IDENTIFIER.fullmatch(episode):
            return error(400, "an episode id must match [A-Za-z0-9._:/@+=-]{1,128}")
        return self.control(lambda: self.engine.forget(episode))

    def cancel(self, body):
        token = body.get("speculative") if isinstance(body, dict) else None
        if not isinstance(token, str) or not IDENTIFIER.fullmatch(token):
            return error(400, "a speculative token must match [A-Za-z0-9._:/@+=-]{1,128}")
        self.engine.cancel(token)
        return 200, dict(cancelled=token)

    def chat(self, body, headers):
        """-> (HTTP status, JSON body)."""
        received = time.perf_counter()
        if not isinstance(body, dict):
            return error(400, "the chat request body must be a JSON object")
        headers = {str(k).lower(): v for k, v in headers.items()}
        episode, token = headers.get(EPISODE_HEADER.lower()), headers.get(SPECULATIVE_HEADER.lower())
        for name, value in ((EPISODE_HEADER, episode), (SPECULATIVE_HEADER, token)):
            if value is not None and not IDENTIFIER.fullmatch(value):
                return error(400, f"{name} must match [A-Za-z0-9._:/@+=-]{{1,128}}")
        if token is not None and episode is None:
            return error(400, f"{SPECULATIVE_HEADER} needs {EPISODE_HEADER}")
        job = self.engine.submit(body, episode, token)
        job.wait()
        if job.error is not None:
            if isinstance(job.error, RequestError):
                return error(400, str(job.error))
            return error(500, str(job.error), "server_error")
        result = job.result
        if result.get("cancelled"):
            self.log(dict(episode=episode, speculative=token, cancelled=True, kept_tokens=result["kept_tokens"],
                          request_s=time.perf_counter() - received))
            return 200, dict(cancelled=True, speculative=token, kept_tokens=result["kept_tokens"])
        wanted = body.get("return_token_ids") is True
        prompt_tokens, completion_tokens = len(result["prompt_token_ids"]), len(result["token_ids"])
        response = openai_response(self.model_name, result["text"], result["finish_reason"], result["stop_reason"],
                                   prompt_tokens, completion_tokens, result["cached_tokens"],
                                   result["prompt_token_ids"] if wanted else None,
                                   result["token_ids"] if wanted else None)
        response["echotree"] = dict(result["stats"], episode=episode, speculative=token)
        self.log(dict(episode=episode, speculative=token, prompt_tokens=prompt_tokens,
                      cached_tokens=result["cached_tokens"], completion_tokens=completion_tokens,
                      finish_reason=result["finish_reason"], request_s=time.perf_counter() - received,
                      **result["stats"]))
        return 200, response

    def log(self, row):
        if self.log_path is None:
            return
        line = json.dumps(dict(time=time.time(), **row), ensure_ascii=False) + "\n"
        with self._log_lock, self.log_path.open("a") as f:
            f.write(line)


def make_handler(app):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def address_string(self):           # Unix sockets have no client address
            return "local"

        def send(self, status, body=None):
            data = b"" if body is None else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            if self.close_connection:
                self.send_header("Connection", "close")
            if body is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def body_length(self):
            try:
                return int(self.headers.get("Content-Length", 0))
            except ValueError:
                return -1

        def read_json(self, limit=MAX_BODY):
            n = self.body_length()
            if not 0 < n <= limit:
                self.close_connection = True            # whatever body there is stays unread
                self.send(*error(400, "request body missing or too large"))
                return None
            try:
                return json.loads(self.rfile.read(n))
            except ValueError:
                self.send(*error(400, "invalid JSON"))
                return None

        def allowed(self, path):
            if app.authorized(path, self.headers.get("Authorization")):
                return True
            self.close_connection = True                # whatever body there is stays unread
            self.send(*error(401, "Unauthorized", "authentication_error"))
            return False

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if not self.allowed(path):
                return None
            if path == "/health":
                return self.send(200 if app.healthy() else 503)
            if path == "/v1/models":
                return self.send(200, app.models())
            if path == "/v1/echotree/state":
                return self.send(*app.state())
            return self.send(*error(404, "Not Found"))

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if not self.allowed(path):
                return None
            if path == "/v1/echotree/cancel":
                body = self.read_json(4096)
                return None if body is None else self.send(*app.cancel(body))
            if path == "/v1/echotree/reset":
                n = self.body_length()                  # the call takes no arguments: a small body is read and dropped
                if 0 < n <= 4096:
                    self.rfile.read(n)
                elif n != 0:
                    self.close_connection = True
                return self.send(*app.reset())
            if path == "/v1/echotree/forget":
                body = self.read_json(4096)
                return None if body is None else self.send(*app.forget(body))
            if path == "/v1/chat/completions":
                body = self.read_json()
                return None if body is None else self.send(*app.chat(body, dict(self.headers.items())))
            self.close_connection = True                # whatever body there is stays unread
            return self.send(*error(404, "Not Found"))
    return Handler


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def start(app, *, host=None, port=None, uds=None):
    """Start the listeners (one thread per connection); returns (servers, addresses). ``stop`` ends them."""
    if uds is None and port is None:
        raise ValueError("a TCP port or a Unix socket path is required")
    handler = make_handler(app)
    servers, where = [], {}
    if uds is not None:
        uds = Path(uds)
        uds.unlink(missing_ok=True)
        server = _ThreadingUnixServer(str(uds), handler)
        os.chmod(uds, 0o600)
        servers.append(server)
        where["uds"] = str(uds)
    if port is not None:
        http.server.ThreadingHTTPServer.allow_reuse_address = True
        server = http.server.ThreadingHTTPServer((host or "127.0.0.1", int(port)), handler)
        server.daemon_threads = True
        servers.append(server)
        where["url"] = "http://%s:%d" % server.server_address[:2]
    for server in servers:
        threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True).start()
    return servers, where


def stop(servers, uds=None):
    for server in servers:
        server.shutdown()
        server.server_close()
    if uds is not None:
        Path(uds).unlink(missing_ok=True)
