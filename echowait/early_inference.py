"""Speculative early inference with context prefill: the client side.

While the screen settles after an action, the model server would idle. ``EarlyInference`` gives
it work that pays off whatever the screen does next:

* **Context prefill.** Once a reply is parsed, the next prompt is known except for its final user
  message, which will carry the new screenshot. ``prefill`` sends that prefix as a one-token
  request in the background, so the serving engine has it cached when the real request arrives.
* **Speculative trials.** Every captured screenshot may be the one that is released.
  ``candidate`` starts the request for it right away, as a trial. One trial runs at a time: a
  candidate whose request equals the running trial's changes nothing; a different one cancels
  the trial and starts a new one.
* **Exact reuse.** ``reply(body)`` returns the model's reply to ``body``. A running trial is kept
  only if its request equals ``body`` (the same messages and the same screenshot bytes);
  otherwise it is cancelled and ``body`` is sent directly. The caller always gets the reply to
  exactly the request it asked for.

    early = EarlyInference(client, new_episode_id())
    early.prefill(prefill_body(request))            # after a reply: what is known of the next prompt
    early.candidate(request, key)                   # for each captured screenshot
    status, reply, info = early.reply(request)      # for the released screenshot
    early.close()                                   # when the task ends: the server forgets the episode

Draft recycling happens in the serving engine: it keeps the tokens of the most recently cancelled
trial and offers them to EchoTree as drafts for the restarted request. The client only cancels.

``client`` is a ``PolicyClient`` or any object with ``chat(body, headers) -> (status, json)`` and
``cancel(token)``; if it also has ``forget(episode_id)``, ``close`` calls it. Every request of a
task run carries the episode id in ``X-EchoTree-Episode``; a trial adds a fresh token in
``X-EchoTree-Speculative``; a prefill carries neither, so it stays out of the episode's history.

``record``, if given, receives one dict per event:

    {"kind": "prefill", "seconds": 0.21, "status": 200, "usage": {...}}
    {"kind": "trial", "outcome": "kept", "key": ..., "token": ..., "tag": ..., "seconds": 1.9,
     "head_start_s": 1.2}
    {"kind": "trial", "outcome": "replaced", "key": ..., "token": ..., "tag": ..., "seconds": 0.7,
     "finished_before_cancel": False, "kept_tokens": 31}

A trial that is kept or cancelled ends in exactly one row. Its ``outcome`` is ``"kept"`` (it
answered the step), ``"replaced"`` (a later screenshot gave another request), ``"other_body"``
(the step asked for another request) or ``"episode_end"`` (still open at ``close``).
``head_start_s`` is how long a kept trial had been running when its reply was asked for;
``kept_tokens`` is the number of tokens the server retained from a cancelled trial. A trial whose
own request failed is handed to the caller by ``reply`` (``source: "trial_failed"``).
"""
from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Any, Callable, Protocol

EPISODE_HEADER = "X-EchoTree-Episode"
SPECULATIVE_HEADER = "X-EchoTree-Speculative"
_EPISODE_ID = re.compile(r"[A-Za-z0-9._:/@+=-]{1,128}")


class ChatClient(Protocol):
    """What ``EarlyInference`` needs of a client; ``echowait.PolicyClient`` provides it."""

    def chat(self, body: dict, headers: dict[str, str]) -> tuple[int, Any]: ...

    def cancel(self, token: str) -> None: ...

    # optional: ``forget(episode_id)``, called once when the task run ends


def new_episode_id() -> str:
    """A fresh episode id for one task run."""
    return uuid.uuid4().hex


def prefill_body(payload: dict) -> dict | None:
    """The prefill request of a chat payload: its messages without the final user message.

    The request asks for one token at temperature 0. ``None`` when the payload does not end with an
    assistant message followed by a user message (a task's first call, for example): nothing to prefill.
    """
    messages = payload["messages"]
    if len(messages) < 3 or messages[-1]["role"] != "user" or messages[-2]["role"] != "assistant":
        return None
    body = dict(model=payload["model"], messages=messages[:-1], max_tokens=1, temperature=0)
    if payload.get("top_p") is not None:
        body["top_p"] = payload["top_p"]
    return body


class _Trial:
    """One speculative request: its body, its token and, once its thread ends, its reply."""

    def __init__(self, body: dict, key: Any, started: float, tag: Any):
        self.body, self.key, self.started, self.tag = body, key, started, tag
        self.token = uuid.uuid4().hex
        self.status = self.reply = self.ended = self.thread = None


class EarlyInference:
    """Prefill, speculative trials and exact reuse for the model calls of one task run.

    ``counts`` tallies the run: ``prefills`` sent, ``trials`` started, how they ended (``kept``,
    ``replaced``, ``other_body``, ``episode_end``) and ``direct`` requests sent without a trial.
    ``join_s`` bounds the wait for a trial's HTTP request to return.
    """

    def __init__(self, client: ChatClient, episode_id: str, *, record: Callable[[dict], object] | None = None,
                 clock: Callable[[], float] = time.monotonic, join_s: float = 600.0):
        if not isinstance(episode_id, str) or not _EPISODE_ID.fullmatch(episode_id):
            raise ValueError(f"episode_id must match {_EPISODE_ID.pattern}")
        self.client, self.episode_id = client, episode_id
        self.record = record or (lambda row: None)
        self.clock, self.join_s = clock, join_s
        self.trial: _Trial | None = None            # the running trial
        self.counts = dict(prefills=0, trials=0, kept=0, replaced=0, other_body=0, episode_end=0, direct=0)
        self._prefilling: threading.Thread | None = None
        self._closed = False

    def prefill(self, body: dict | None) -> bool:
        """Send a prefill request in the background; ``None`` (nothing to prefill) is skipped."""
        if body is None:
            return False
        self.counts["prefills"] += 1
        started = self.clock()

        def run():
            try:
                status, reply = self.client.chat(body, {})
            except Exception as exc:                # recorded here; the step's own request reports a server fault
                status, reply = None, dict(error=repr(exc))
            self.record(dict(kind="prefill", seconds=self.clock() - started, status=status,
                             usage=reply.get("usage") if isinstance(reply, dict) else None))
        self._prefilling = threading.Thread(target=run, daemon=True)
        self._prefilling.start()
        return True

    def candidate(self, body: dict, key: Any, tag: Any = None) -> bool:
        """A captured screenshot gave the request ``body``: make sure a trial runs on it.

        Returns True when a new trial was started. ``key`` names the screenshot (for example its
        SHA-256) and ``tag`` is any JSON value; both are copied into the trial's record row.
        """
        trial = self.trial
        if trial is not None and trial.body == body:
            return False
        if trial is not None:
            self._cancel(trial, "replaced")
        trial = self.trial = _Trial(body, key, self.clock(), tag)

        def run():
            try:
                trial.status, trial.reply = self.client.chat(
                    body, {EPISODE_HEADER: self.episode_id, SPECULATIVE_HEADER: trial.token})
            except Exception as exc:
                trial.status, trial.reply = None, dict(error=repr(exc))
            trial.ended = self.clock()
        trial.thread = threading.Thread(target=run, daemon=True)
        trial.thread.start()
        self.counts["trials"] += 1
        return True

    def reply(self, body: dict) -> tuple[int | None, Any, dict]:
        """``(status, json, info)``: the model's reply to ``body``.

        ``info["source"]`` is ``"trial"`` (the running trial had this body and answered),
        ``"trial_failed"`` (it had this body and its request failed; ``status`` and ``json`` are
        what it got) or ``"direct"`` (sent now). ``head_start_s`` is how long the trial had been
        running when the reply was asked for, ``waited_s`` the wait from then on.
        """
        trial, self.trial = self.trial, None
        asked = self.clock()
        if trial is not None and trial.body == body:
            trial.thread.join(self.join_s)
            answer = trial.reply if isinstance(trial.reply, dict) else {}
            source = "trial_failed"
            if trial.status == 200 and not answer.get("cancelled"):
                source = "trial"
                self.counts["kept"] += 1
                self.record(dict(kind="trial", outcome="kept", key=trial.key, token=trial.token, tag=trial.tag,
                                 seconds=trial.ended - trial.started, head_start_s=asked - trial.started))
            return trial.status, trial.reply, dict(source=source, head_start_s=asked - trial.started,
                                                   waited_s=self.clock() - asked, tag=trial.tag)
        if trial is not None:
            self._cancel(trial, "other_body")
        self.counts["direct"] += 1
        status, answer = self.client.chat(body, {EPISODE_HEADER: self.episode_id})
        return status, answer, dict(source="direct", head_start_s=0.0, waited_s=self.clock() - asked)

    def close(self) -> None:
        """The task ended: cancel a trial that is still open, wait for a prefill in flight and tell
        the server that the episode is over."""
        trial, self.trial = self.trial, None
        if trial is not None:
            self._cancel(trial, "episode_end")
        if self._prefilling is not None:
            self._prefilling.join(self.join_s)
        forget = getattr(self.client, "forget", None)
        if forget is not None and not self._closed:
            try:
                forget(self.episode_id)
            except Exception as exc:                # the run is over either way; the server ages episodes out
                self.record(dict(kind="forget", error=repr(exc)))
        self._closed = True

    def _cancel(self, trial: _Trial, outcome: str) -> None:
        self.client.cancel(trial.token)
        trial.thread.join(self.join_s)              # the server has let go of the request: cancelled, or finished
        self.counts[outcome] += 1
        answer = trial.reply if isinstance(trial.reply, dict) else {}
        self.record(dict(kind="trial", outcome=outcome, key=trial.key, token=trial.token, tag=trial.tag,
                         seconds=(trial.ended if trial.ended is not None else self.clock()) - trial.started,
                         finished_before_cancel=trial.status == 200 and not answer.get("cancelled"),
                         kept_tokens=answer.get("kept_tokens")))
