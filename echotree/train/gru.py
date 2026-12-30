"""Cross-task GRU drafter: a small next-token model of the target model's responses.

The model is ``echotree.drafter.student.Student``: a GRU over the response tokens that uses the
target model's vocabulary and ties its input and output embeddings, with an output bias (two layers
of width 512 by default; ``vocab_size`` rows, at least the largest token id plus one). It is trained
on 64-token windows of the responses of the training tasks and validated on the validation tasks:
AdamW, a linear warm-up to the peak learning rate followed by cosine decay, gradient clipping, bf16
autocast on a GPU and fp32 on a CPU.

``train_gru`` writes three files:

``gru-drafter.pt``     the checkpoint ``echotree.drafter.student.StudentDrafter`` loads;
``shortlist.json``     the token ids of the drafter's output layer;
``gru-training.json``  settings, data sizes, the loss curve and the validation metrics.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from echotree.drafter.student import VOCAB, Student, StudentDrafter, load_shortlist

from .trajectories import Response, file_sha256

GRU_FILE, SHORTLIST_FILE, TRAINING_FILE = "gru-drafter.pt", "shortlist.json", "gru-training.json"
WINDOW = 64               # tokens per training window
MIN_WINDOW_TOKENS = 9     # shorter windows (short tails of responses) are left out
EMBEDDING_STD = 0.04      # initial scale of the tied embedding
EVAL_BATCH = 64
LOG_EVERY = 100           # steps between two points of the loss curve
ALTERNATIVES = 64         # first-token alternatives of the drafter


class TrainableGRU(Student):
    """The drafter's GRU with its training readout: logits over the whole vocabulary, from the tied
    embedding and the output bias. Its state dict is the one ``StudentDrafter`` loads."""

    def __init__(self, width: int, layers: int, vocab_size: int = VOCAB):
        super().__init__(width, layers, vocab_size)
        nn.init.normal_(self.embedding.weight, std=EMBEDDING_STD)

    def forward(self, tokens):
        return F.linear(self.features(tokens), self.embedding.weight, self.bias)


def windows(responses: Iterable[Sequence[int]], size: int = WINDOW,
            min_tokens: int = MIN_WINDOW_TOKENS) -> tuple[np.ndarray, np.ndarray]:
    """Next-token windows (inputs, targets), int64 [n, size], over each response with stride ``size``.

    A window holds up to ``size`` (token, next token) pairs. The last window of a response is padded
    with input 0 and target -100, which the loss ignores; windows of fewer than ``min_tokens``
    tokens are left out.
    """
    xs, ys = [], []
    for tokens in responses:
        ids = np.asarray(tokens, dtype=np.int64)
        for begin in range(0, max(0, len(ids) - 1), size):
            block = ids[begin:begin + size + 1]
            if len(block) < min_tokens:
                continue
            x = np.zeros(size, dtype=np.int64)
            y = np.full(size, -100, dtype=np.int64)
            x[:len(block) - 1], y[:len(block) - 1] = block[:-1], block[1:]
            xs.append(x)
            ys.append(y)
    if not xs:
        raise ValueError(f"no response has the {min_tokens} tokens a window needs")
    return np.stack(xs), np.stack(ys)


def learning_rate(step: int, total_steps: int, *, peak: float, warmup_steps: int) -> float:
    """Learning rate of step 1..total_steps: linear warm-up to the peak, then cosine decay to 10% of it."""
    if step <= warmup_steps:
        return peak * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def shortlist_ids(responses: Iterable[Sequence[int]], extra_ids: Iterable[int] = ()) -> list[int]:
    """Sorted token ids of the responses, plus ``extra_ids`` (stop and control tokens)."""
    ids = {int(token) for token in extra_ids}
    for tokens in responses:
        ids.update(tokens)
    return sorted(ids)


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate(model: TrainableGRU, x: np.ndarray, y: np.ndarray, device: torch.device) -> dict:
    """Next-token cross-entropy and top-1 accuracy over the windows (x, y)."""
    model.eval()
    tokens = correct = 0
    loss = 0.0
    for begin in range(0, len(x), EVAL_BATCH):
        inputs = torch.tensor(x[begin:begin + EVAL_BATCH], device=device)
        targets = torch.tensor(y[begin:begin + EVAL_BATCH], device=device)
        with _autocast(device):
            logits = model(inputs)
        loss += float(F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1), reduction="sum"))
        mask = targets != -100
        tokens += int(mask.sum())
        correct += int(((logits.argmax(-1) == targets) & mask).sum())
    model.train()
    return {"tokens": tokens, "cross_entropy": loss / tokens, "top1": correct / tokens}


def train_gru(responses: Iterable[Response], train_tasks: set[str], val_tasks: set[str], out_dir, *,
              width: int = 512, layers: int = 2, epochs: float = 4, batch_size: int = 64, lr: float = 2e-3,
              weight_decay: float = 0.01, clip: float = 1.0, warmup_steps: int = 200, seed: int = 0,
              device: str = "cpu", threads: int | None = None, shortlist_extra_ids: Iterable[int] = (),
              vocab_size: int = VOCAB, log: Callable[[str], None] | None = None) -> dict:
    """Train the GRU drafter and write its checkpoint, shortlist and training summary into ``out_dir``.

    A step draws ``batch_size`` training windows at random, and ``epochs`` sets the number of steps:
    ``ceil(epochs * windows / batch_size)``. ``lr`` is the peak learning rate. Returns the summary.
    """
    responses = sorted(responses, key=lambda r: (r.task, r.run, r.step))     # one window order for any input order
    train = [r.tokens for r in responses if r.task in train_tasks]
    val = [r.tokens for r in responses if r.task in val_tasks]
    if not train or not val:
        raise ValueError("training and validation tasks need at least one response each")
    shortlist = shortlist_ids(train, shortlist_extra_ids)
    for token in (shortlist[0], shortlist[-1], max(max(tokens) for tokens in val)):
        if not 0 <= token < vocab_size:
            raise ValueError(f"token id {token} is outside the drafter's vocabulary of {vocab_size} ids "
                             "(see vocab_size)")
    if len(shortlist) < ALTERNATIVES:
        raise ValueError(f"the shortlist has {len(shortlist)} token ids; the drafter needs at least {ALTERNATIVES}")
    if epochs <= 0 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    tx, ty = windows(train)
    vx, vy = windows(val)
    steps = math.ceil(epochs * len(tx) / batch_size)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if threads is not None:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model = TrainableGRU(width, layers, vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    started, trained_tokens, curve = time.perf_counter(), 0, []
    for step in range(1, steps + 1):
        rate = learning_rate(step, steps, peak=lr, warmup_steps=warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        index = rng.integers(0, len(tx), size=batch_size)
        x = torch.tensor(tx[index], device=device)
        y = torch.tensor(ty[index], device=device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):
            loss = F.cross_entropy(model(x).float().flatten(0, 1), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        trained_tokens += int((y != -100).sum())
        if step == 1 or step % LOG_EVERY == 0 or step == steps:
            curve.append({"step": step, "loss": float(loss.detach()), "lr": rate,
                          "seconds": round(time.perf_counter() - started, 1)})
            if log is not None:
                log(json.dumps(curve[-1]))
    validation = evaluate(model, vx, vy, device)
    seconds = round(time.perf_counter() - started, 1)

    checkpoint, shortlist_path = out_dir / GRU_FILE, out_dir / SHORTLIST_FILE
    torch.save({"state_dict": model.cpu().state_dict(),
                "config": {"width": width, "layers": layers, "vocab": vocab_size}}, checkpoint)
    shortlist_path.write_text(json.dumps({"ids": shortlist}) + "\n")
    # Both files go once through the drafter's own loaders and one proposal, as they will at inference time.
    StudentDrafter(checkpoint, device="cpu", shortlist=load_shortlist(shortlist_path)).propose(val[0][:1])

    covered = set(shortlist)
    val_tokens = [token for tokens in val for token in tokens]
    summary = {
        "settings": {"width": width, "layers": layers, "epochs": epochs, "batch_size": batch_size, "lr": lr,
                     "weight_decay": weight_decay, "clip": clip, "warmup_steps": warmup_steps, "seed": seed,
                     "window": WINDOW, "device": str(device)},
        "parameters": sum(p.numel() for p in model.parameters()),
        "vocabulary": vocab_size,
        "train": {"tasks": sorted(train_tasks), "responses": len(train), "windows": len(tx),
                  "tokens": int((ty != -100).sum())},
        "validation": {"tasks": sorted(val_tasks), "responses": len(val), "windows": len(vx), **validation,
                       "shortlist_coverage": sum(token in covered for token in val_tokens) / len(val_tokens)},
        "steps": steps, "trained_tokens": trained_tokens, "seconds": seconds, "loss_curve": curve,
        "shortlist": {"file": str(shortlist_path), "sha256": file_sha256(shortlist_path), "ids": len(shortlist)},
        "gru": {"file": str(checkpoint), "sha256": file_sha256(checkpoint)},
    }
    (out_dir / TRAINING_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    return summary
