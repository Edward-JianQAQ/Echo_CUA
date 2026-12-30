"""Shared test setup: import paths, thread limits, a numba cache outside the sources, and synthetic
trajectories.

``ECHOTREE_ROOT`` names the folder that holds the ``echotree`` package; it defaults to the repository
these tests are in.
"""
import atexit
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = os.environ.get("ECHOTREE_ROOT", str(Path(__file__).resolve().parents[1]))
if ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = tempfile.mkdtemp(prefix="echotree-numba-")
    atexit.register(shutil.rmtree, os.environ["NUMBA_CACHE_DIR"], ignore_errors=True)


def raises(error, function, *args, **kwargs):
    """The message of the ``error`` that ``function`` must raise."""
    try:
        function(*args, **kwargs)
    except error as caught:
        return str(caught)
    raise AssertionError(f"{error.__name__} not raised")


def skip(reason):
    """Leave the running test out: a skip under pytest, a printed note when the file runs as a script."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f"skipped: {reason}")


def synthetic_rows(seed=0, vocabularies=(6, 14, 40, 90), steps=5, first_token=1000):
    """Trajectory rows (``token_ids``) with repetitive content, one task per vocabulary size.

    A response mixes spans copied from the episode so far (earlier responses and its own start) with
    fresh tokens, so prefixes have few to very many candidates and short to long matches. Task 0 is
    run twice (``run`` a and b); the other tasks have no ``run``.
    """
    rng = random.Random(seed)
    rows = []
    for task, vocabulary in enumerate(vocabularies):
        for run in ("a", "b") if task == 0 else (None,):
            history = []
            for step in range(1, steps + 1):
                tokens = [first_token + rng.randrange(vocabulary)]
                length = rng.randrange(30, 130)
                while len(tokens) < length:
                    if rng.random() < 0.6:
                        source = rng.choice(history + [tokens])
                        start = rng.randrange(len(source))
                        tokens.extend(source[start:start + rng.randrange(3, 90)])
                    else:
                        tokens.extend(first_token + rng.randrange(vocabulary) for _ in range(rng.randrange(1, 12)))
                history.append(tokens)
                row = {"task": f"task-{task}", "step": step, "token_ids": tokens}
                if run is not None:
                    row["run"] = run
                rows.append(row)
    return rows


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def write_tokenizer(folder, words):
    """Save a word-level tokenizer ([UNK] = 0, ``words`` = 1, 2, ...) as a local tokenizer folder."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocabulary = {"[UNK]": 0, **{word: index for index, word in enumerate(words, 1)}}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(str(folder))
    return str(folder)
