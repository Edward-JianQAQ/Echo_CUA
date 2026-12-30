"""The offline input: the target model's own trajectories on other tasks.

A trajectory is the sequence of responses the model gave on one task. A trajectory file is JSON
Lines with one object per model call::

    {"task": "<task id>", "step": 1, "response": "<the model's full response text>"}

``task``       string id of the task.
``step``       integer that orders the calls of a task (1, 2, 3, ...).
``run``        optional string. When a task was run several times, every (task, run) pair is one
               episode; without it a task is one episode. The intra-task history of a call is the
               earlier responses of its own episode.
``response``   the response text. It is encoded with the target model's tokenizer, without special
               tokens. Nothing is added to the encoded text unless ``append_stop_token`` is set,
               which ends every text response with the model's stop token.
``token_ids``  given instead of ``response``: the response's token ids exactly as the server
               generated them. They are used as they are.

Lines may come in any order and blank lines are skipped; every (task, run, step) occurs once.
Use one convention for a whole file: either every response ends with its stop token or none does.

The components are split by task: the acceptance rates use every task, the GRU drafter trains on
the training tasks and is validated on the validation tasks (``split_tasks``).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

# File names that define a tokenizer; those a tokenizer has enter its digest (``tokenizer_sha256``).
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "added_tokens.json",
                   "special_tokens_map.json", "tiktoken.model", "tokenizer.model", "spiece.model",
                   "sentencepiece.bpe.model")


@dataclass(frozen=True)
class Response:
    """One model call of a trajectory: its place in the episode and its token ids."""
    task: str
    run: str
    step: int
    tokens: tuple[int, ...]


def text_encoder(tokenizer: str, *, trust_remote_code: bool = False) -> Callable[[str], list[int]]:
    """Encoder of response text with the target model's tokenizer (a Hugging Face id or a local folder).

    The tokenizer is loaded on first use, so a file that holds only ``token_ids`` never loads it.
    """
    loaded = []

    def encode(text: str) -> list[int]:
        if not loaded:
            from transformers import AutoTokenizer
            loaded.append(AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=trust_remote_code))
        return loaded[0].encode(text, add_special_tokens=False)

    return encode


def file_sha256(path) -> str:
    """SHA-256 of a file's content, in hex."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_sha256(tokenizer: str) -> str:
    """Digest that identifies a tokenizer (a Hugging Face id or a local folder).

    It is the SHA-256 of the canonical JSON ``{file name: SHA-256 of the file}`` over the tokenizer's
    files: those of ``TOKENIZER_FILES`` that it has, and any ``tokenization*.py`` in its folder. The
    acceptance rates carry this digest and the drafter configuration repeats it, so a drafter never
    pairs a table with another model's tokenizer.
    """
    from transformers.utils import cached_file
    tokenizer = str(tokenizer)
    folder = Path(cached_file(tokenizer, "tokenizer_config.json")).parent
    files = {}
    for name in TOKENIZER_FILES:
        try:
            path = cached_file(tokenizer, name)
        except OSError:
            path = None
        if path is not None:        # the tokenizer has a file of this name
            files[name] = file_sha256(path)
    files.update({path.name: file_sha256(path) for path in sorted(folder.glob("tokenization*.py"))})
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class _RowError(ValueError):
    """A line of a trajectory file that does not have the documented form."""


def _parse(row, encode, stop_token) -> Response:
    if not isinstance(row, dict):
        raise _RowError("expected a JSON object")
    task, step, run = row.get("task"), row.get("step"), row.get("run")
    if not isinstance(task, str) or not task:
        raise _RowError("'task' must be a nonempty string")
    if type(step) is not int:
        raise _RowError("'step' must be an integer")
    if run is not None and not isinstance(run, str):
        raise _RowError("'run' must be a string")
    if ("response" in row) == ("token_ids" in row):
        raise _RowError("give exactly one of 'response' and 'token_ids'")
    if "token_ids" in row:
        tokens = row["token_ids"]
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise _RowError("'token_ids' must be a nonempty list of nonnegative integers")
    else:
        text = row["response"]
        if not isinstance(text, str) or not text:
            raise _RowError("'response' must be nonempty text")
        if encode is None:
            raise _RowError("a tokenizer is needed to encode 'response' text")
        tokens = [int(t) for t in encode(text)]
        if stop_token is not None:
            tokens.append(stop_token)
        if not tokens:
            raise _RowError("'response' encodes to no tokens")
    return Response(task, run or "", step, tuple(tokens))


def read_trajectories(path, *, encode: Callable[[str], Iterable[int]] | None = None,
                      stop_token_id: int | None = None, append_stop_token: bool = False) -> list[Response]:
    """Responses of a trajectory file, sorted by (task, run, step).

    ``encode`` turns response text into token ids (see ``text_encoder``). With ``append_stop_token``
    every text response ends with ``stop_token_id``. A line that does not have the documented form
    is reported with its line number.
    """
    if append_stop_token and (stop_token_id is None or stop_token_id < 0):
        raise ValueError("append_stop_token needs a stop token id (a nonnegative integer)")
    stop_token = stop_token_id if append_stop_token else None
    responses, seen = [], set()
    with Path(path).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                response = _parse(json.loads(line), encode, stop_token)
            except (json.JSONDecodeError, _RowError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            key = (response.task, response.run, response.step)
            if key in seen:
                raise ValueError(f"{path}:{number}: step {response.step} of task {response.task!r} occurs twice")
            seen.add(key)
            responses.append(response)
    if not responses:
        raise ValueError(f"{path}: no responses")
    return sorted(responses, key=lambda r: (r.task, r.run, r.step))


def group_episodes(responses: Iterable[Response]) -> dict[tuple[str, str], list[Response]]:
    """Responses per episode (task, run), each in step order."""
    episodes: dict[tuple[str, str], list[Response]] = {}
    for response in sorted(responses, key=lambda r: (r.task, r.run, r.step)):
        episodes.setdefault((response.task, response.run), []).append(response)
    return episodes


def hash_order(tasks: Iterable[str]) -> list[str]:
    """Task ids sorted by the SHA-256 of the id: an order that depends on nothing but the ids."""
    return sorted(tasks, key=lambda task: hashlib.sha256(task.encode()).hexdigest())


def read_task_list(path) -> list[str]:
    """Task ids of a text file with one id per line."""
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def split_tasks(tasks: Iterable[str], *, val_tasks: Iterable[str] | None = None,
                val_fraction: float | None = None) -> tuple[set[str], set[str]]:
    """(training tasks, validation tasks) of the given tasks.

    Either ``val_tasks`` lists the validation tasks, or ``val_fraction`` takes that share of the tasks:
    the first ones in ``hash_order``, so the split is the same for every input order and seed.
    """
    tasks = set(tasks)
    if (val_tasks is None) == (val_fraction is None):
        raise ValueError("give exactly one of val_tasks and val_fraction")
    if val_tasks is not None:
        validation = set(val_tasks)
        unknown = sorted(validation - tasks)
        if unknown:
            raise ValueError(f"{len(unknown)} validation tasks are not in the trajectories, e.g. {unknown[:3]}")
    else:
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")
        validation = set(hash_order(tasks)[:max(1, round(val_fraction * len(tasks)))])
    training = tasks - validation
    if not training or not validation:
        raise ValueError("the split needs at least one training task and one validation task")
    return training, validation
