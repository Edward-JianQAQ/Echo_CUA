"""HTTP client of the EchoTree server: chat completions, the cancellation of speculative trials, episode ends.

    with PolicyClient("http://127.0.0.1:8000") as client:
        status, reply = client.chat({"model": ..., "messages": [...]}, {"X-EchoTree-Episode": episode})
        client.cancel(token)                 # token: the X-EchoTree-Speculative value of a trial
        client.forget(episode)               # the task run is over

The server speaks the OpenAI chat-completions protocol (``POST /v1/chat/completions``,
non-streaming). A request with an ``X-EchoTree-Speculative`` token is a trial;
``POST /v1/echotree/cancel`` with ``{"speculative": token}`` cancels it, and the cancelled
trial's own response is ``{"cancelled": true, "speculative": token, "kept_tokens": n}``.
``POST /v1/echotree/forget`` with ``{"episode": id}`` tells the server that a task run is over,
so it drops the run's history. All requests use the same address. The client is safe to share
between threads, which is how a trial is cancelled while its request is still open.
"""
from __future__ import annotations

import httpx

CHAT_PATH = "/v1/chat/completions"
CANCEL_PATH = "/v1/echotree/cancel"
FORGET_PATH = "/v1/echotree/forget"


class ChatReply(dict):
    """The JSON object of a chat response; ``http`` is the HTTP response it was parsed from.

    A response body that is no JSON object parses as an empty dict, so callers can always read
    the reply as a dict and decide on the status code.
    """

    http: httpx.Response | None = None

    @classmethod
    def of(cls, response: httpx.Response) -> ChatReply:
        try:
            parsed = response.json()
        except ValueError:
            parsed = {}
        reply = cls(parsed if isinstance(parsed, dict) else {})
        reply.http = response
        return reply


class PolicyClient:
    """Connection to one EchoTree server.

    ``base_url`` is the server's address, for example ``http://127.0.0.1:8000``. With ``uds`` the
    connection goes through that Unix socket instead. ``api_key``, if given, is sent as a bearer
    token. ``timeout`` (seconds) applies to chat requests, ``cancel_timeout`` to cancellations.
    ``transport`` replaces the network with any ``httpx`` transport.
    """

    def __init__(self, base_url: str | None = None, uds: str | None = None, api_key: str | None = None,
                 timeout: float = 600.0, *, cancel_timeout: float = 30.0,
                 transport: httpx.BaseTransport | None = None):
        if base_url is None:
            if uds is None and transport is None:
                raise ValueError("give the server's base_url or its Unix socket path (uds)")
            base_url = "http://localhost"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport if transport is not None else httpx.HTTPTransport(uds=uds)
        self.cancel_timeout = cancel_timeout
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(transport=self.transport, headers=headers, timeout=timeout)

    def chat(self, body: dict, headers: dict[str, str] | None = None) -> tuple[int, ChatReply]:
        """Send one chat-completions request; returns ``(status code, reply)``. Blocks until the
        response is complete."""
        response = self._http.post(self.base_url + CHAT_PATH, json=body, headers=headers or {})
        return response.status_code, ChatReply.of(response)

    def cancel(self, token: str) -> None:
        """Cancel the speculative trial that was sent with ``token``."""
        self._http.post(self.base_url + CANCEL_PATH, json={"speculative": token},
                        timeout=self.cancel_timeout).raise_for_status()

    def forget(self, episode_id: str) -> None:
        """Tell the server that the task run ``episode_id`` is over."""
        self._http.post(self.base_url + FORGET_PATH, json={"episode": episode_id},
                        timeout=self.cancel_timeout).raise_for_status()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> PolicyClient:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
