"""Intra-task history: the completed responses of the earlier calls of the same episode (one task run).

``MemoryIndex`` is the immutable per-call snapshot that the candidate pool reads (``echo.build_candidate_pool``).
``EpisodeStore`` keeps the responses per episode key, with a limit on the number of episodes and on the tokens of
one episode. The history is kept outside the prompt, so it holds the earlier responses in full whatever the
prompt keeps of them.

Layout of the history string, for responses y1, y2, ... in completion order::

    [SEP]*PAD  START y1 SEP  START y2 SEP ...  [SEP]*PAD        (START=-1, SEP=-2, PAD=72)

The index holds every position p with mem[p] >= 0 and mem[p+1] >= 0 (a token with a successor), sorted by
(token ascending, position descending), so the pool sees the most recent occurrences first. Every position of a
response, its START marker included, has category 2 ("earlier response"); separators and padding have -1.
"""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .kernels import LIVE_BASE, MEMORY_PAD, SEP, START

REPLY_CATEGORY = 2   # category of candidates taken from an earlier response


def _frozen(array):
    """A read-only copy that cannot be made writeable again (bytes-backed)."""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class MemoryIndex:
    """Read-only retrieval index over the responses of one call-start snapshot."""
    tokens: np.ndarray           # int64 history string (see the module docstring)
    index_tokens: np.ndarray     # int64 token of every indexed position, ascending
    index_positions: np.ndarray  # int64 indexed positions, descending within one token
    categories: np.ndarray       # int64 category per position of the history string (-1 = separator or padding)

    @classmethod
    def from_replies(cls, replies):
        """Build the index from responses (sequences of token ids) in completion order.

        The history string must stay shorter than ``LIVE_BASE``, so that a position fits the recency part of the
        ranking key (``kernels.build_pool``).
        """
        replies = [tuple(int(t) for t in y) for y in replies]
        if any(t < 0 for y in replies for t in y):
            raise ValueError("response token IDs must be nonnegative")
        mem = [SEP] * MEMORY_PAD
        cat = [-1] * MEMORY_PAD
        for y in replies:
            mem.extend([START, *y, SEP])
            cat.extend([REPLY_CATEGORY] * (1 + len(y)) + [-1])
        mem.extend([SEP] * MEMORY_PAD)
        cat.extend([-1] * MEMORY_PAD)
        mem = np.asarray(mem, np.int64)
        if len(mem) >= LIVE_BASE:
            raise ValueError("the intra-task history exceeds the recency key range")
        ok = np.nonzero((mem >= 0) & np.r_[mem[1:] >= 0, False])[0]
        order = np.lexsort((-ok, mem[ok]))
        return cls(_frozen(mem), _frozen(mem[ok][order].astype(np.int64)),
                   _frozen(ok[order].astype(np.int64)), _frozen(np.asarray(cat, np.int64)))


class EpisodeStore:
    """Completed responses per episode key: LRU over episodes, token cap per episode.

    ``begin`` returns the call-start snapshot (the responses completed before this call). A new episode beyond
    ``max_episodes`` first drops the least recently used episode that has no active call. All calls of one
    episode must name the same task.
    ``finish`` appends the call's response (if any) and drops the earliest responses while the episode holds more
    than ``max_tokens`` tokens; ``reset`` forgets one or all episodes.
    """

    def __init__(self, max_episodes=64, max_tokens=1 << 20):
        if max_episodes < 1 or not 1 <= max_tokens < (1 << 24):
            raise ValueError("invalid episode LRU/token capacity")
        self.max_episodes, self.max_tokens = max_episodes, max_tokens
        self._episodes = OrderedDict()  # key -> [task, tuple of responses, ids of the active calls]

    def begin(self, call_id, episode, task):
        if episode not in self._episodes:
            while len(self._episodes) >= self.max_episodes:
                victim = next((key for key, value in self._episodes.items() if not value[2]), None)
                if victim is None:
                    raise RuntimeError("episode capacity exhausted by active calls")
                del self._episodes[victim]
            self._episodes[episode] = [task, (), set()]
        value = self._episodes[episode]
        if value[0] != task:
            raise ValueError("one episode cannot mix tasks")
        value[2].add(call_id)
        self._episodes.move_to_end(episode)
        return value[1]

    def finish(self, call_id, episode, reply):
        value = self._episodes[episode]
        value[2].discard(call_id)
        if reply:
            value[1] += (tuple(int(t) for t in reply),)
            while value[1] and sum(len(y) for y in value[1]) > self.max_tokens:
                value[1] = value[1][1:]
        self._episodes.move_to_end(episode)

    def reset(self, episode=None):
        keys = list(self._episodes) if episode is None else [episode]
        if any(self._episodes[k][2] for k in keys if k in self._episodes):
            raise RuntimeError("cannot reset an episode with an active call")
        for key in keys:
            self._episodes.pop(key, None)

    def replies(self, episode):
        """Completed responses of one episode (empty if unknown)."""
        value = self._episodes.get(episode)
        return () if value is None else value[1]

    def __len__(self):
        return len(self._episodes)
