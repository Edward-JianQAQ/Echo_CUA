"""Build EchoTree's offline components from the target model's own trajectories on other tasks.

  python -m echotree.train acceptance --trajectories T.jsonl --tokenizer MODEL --out OUT
      intra-task acceptance rates                 -> OUT/acceptance-rates.npz
  python -m echotree.train gru --trajectories T.jsonl --tokenizer MODEL --stop-token-id ID --val-tasks V.txt --out OUT
      cross-task GRU drafter and its shortlist    -> OUT/gru-drafter.pt, OUT/shortlist.json, OUT/gru-training.json
  python -m echotree.train config --acceptance OUT/acceptance-rates.npz --gru OUT/gru-drafter.pt \\
        --shortlist OUT/shortlist.json --base BASE.yaml --model MODEL --out my-drafter.yaml
      drafter configuration that loads the three files, with their SHA-256 digests
      (without --gru and --shortlist: a configuration for intra-task drafting only)

T.jsonl holds one model call per line: {"task": "<task id>", "step": 1, "response": "<text>"}, with
"token_ids": [...] in place of "response" when the generated token ids were recorded, and an optional
"run" for tasks that were run several times (see echotree/train/trajectories.py). The acceptance rates use every
task; the GRU drafter trains on the training tasks and is validated on the validation tasks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _trajectory_options(parser: argparse.ArgumentParser, *, tokenizer_required: bool, stop_token_use: str) -> None:
    parser.add_argument("--trajectories", required=True, metavar="FILE",
                        help="JSON Lines file of the model's responses")
    parser.add_argument("--tokenizer", required=tokenizer_required, metavar="MODEL",
                        help="tokenizer of the target model: a Hugging Face id or a local folder")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="allow a tokenizer that ships its own code")
    parser.add_argument("--stop-token-id", type=int, metavar="ID",
                        help=f"token id that ends a response of the target model; {stop_token_use}")
    parser.add_argument("--append-stop-token", action="store_true",
                        help="end every response given as text with the stop token id")
    parser.add_argument("--out", required=True, metavar="DIR", help="output folder")


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser; the defaults of ``gru`` are the published training recipe."""
    parser = argparse.ArgumentParser(prog="python -m echotree.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    acceptance = commands.add_parser("acceptance", help="intra-task acceptance rates")
    _trajectory_options(acceptance, tokenizer_required=True, stop_token_use="used by --append-stop-token")
    acceptance.add_argument("--workers", type=int, default=1, metavar="N", help="worker processes (default 1)")

    gru = commands.add_parser("gru", help="cross-task GRU drafter and its shortlist")
    _trajectory_options(gru, tokenizer_required=False,
                        stop_token_use="it joins the shortlist and is used by --append-stop-token")
    split = gru.add_mutually_exclusive_group(required=True)
    split.add_argument("--val-tasks", metavar="FILE", help="text file with one validation task id per line")
    split.add_argument("--val-fraction", type=float, metavar="F",
                       help="share of the tasks used for validation, chosen by a hash of the task id")
    gru.add_argument("--shortlist-extra-ids", type=int, nargs="+", default=[], metavar="ID",
                     help="further token ids the shortlist covers, such as the tokenizer's control tokens")
    gru.add_argument("--width", type=int, default=512, metavar="N", help="hidden size (default 512)")
    gru.add_argument("--layers", type=int, default=2, metavar="N", help="GRU layers (default 2)")
    gru.add_argument("--epochs", type=float, default=4, metavar="N",
                     help="training steps = epochs x training windows / batch size (default 4)")
    gru.add_argument("--batch-size", type=int, default=64, metavar="N", help="windows per step (default 64)")
    gru.add_argument("--lr", type=float, default=2e-3, metavar="LR", help="peak learning rate (default 2e-3)")
    gru.add_argument("--weight-decay", type=float, default=0.01, metavar="W",
                     help="AdamW weight decay (default 0.01)")
    gru.add_argument("--clip", type=float, default=1.0, metavar="NORM", help="gradient-norm clipping (default 1.0)")
    gru.add_argument("--warmup-steps", type=int, default=200, metavar="N",
                     help="linear warm-up steps (default 200)")
    gru.add_argument("--vocab-size", type=int, metavar="N",
                     help="rows of the GRU's embedding: at least the largest token id plus one "
                          "(default 152064, the Qwen2 / Qwen2.5 tokenizers)")
    gru.add_argument("--seed", type=int, default=0, metavar="S",
                     help="seed of the initial weights and the batches (default 0)")
    gru.add_argument("--device", default="cpu", help="cpu or cuda (default cpu)")
    gru.add_argument("--threads", type=int, metavar="K", help="CPU threads (default: all cores)")

    config = commands.add_parser("config", help="drafter configuration for the built files")
    config.add_argument("--acceptance", required=True, metavar="FILE", help="acceptance-rates.npz")
    config.add_argument("--gru", metavar="FILE", help="gru-drafter.pt (without it: intra-task drafting only)")
    config.add_argument("--shortlist", metavar="FILE", help="shortlist.json (given together with --gru)")
    config.add_argument("--base", required=True, metavar="YAML",
                        help="existing drafter configuration whose other settings are kept")
    config.add_argument("--model", required=True, help="name of the target model")
    config.add_argument("--revision", help="revision of the target model")
    config.add_argument("--stop-token-ids", type=int, nargs="+", metavar="ID",
                        help="token ids that end a response of the target model, recorded in the configuration "
                             "(default: those of the base configuration)")
    config.add_argument("--name", help="name of the configuration (default: echotree-<model>)")
    config.add_argument("--out", required=True, metavar="YAML", help="drafter configuration to write")
    return parser


def _responses(args: argparse.Namespace):
    from .trajectories import read_trajectories, text_encoder
    encode = None
    if args.tokenizer:
        encode = text_encoder(args.tokenizer, trust_remote_code=args.trust_remote_code)
    return read_trajectories(args.trajectories, encode=encode, stop_token_id=args.stop_token_id,
                             append_stop_token=args.append_stop_token)


def _acceptance(args: argparse.Namespace) -> dict:
    from .acceptance import ACCEPTANCE_FILE, build_acceptance
    from .trajectories import tokenizer_sha256
    responses = _responses(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    return build_acceptance(responses, out / ACCEPTANCE_FILE, tokenizer_sha256=tokenizer_sha256(args.tokenizer),
                            workers=args.workers)


def _gru(args: argparse.Namespace) -> dict:
    from .gru import train_gru
    from .trajectories import read_task_list, split_tasks
    responses = _responses(args)
    val_tasks = read_task_list(args.val_tasks) if args.val_tasks else None
    train, val = split_tasks({r.task for r in responses}, val_tasks=val_tasks, val_fraction=args.val_fraction)
    extra_ids = list(args.shortlist_extra_ids)
    if args.stop_token_id is not None:
        extra_ids.append(args.stop_token_id)
    summary = train_gru(responses, train, val, args.out, width=args.width, layers=args.layers, epochs=args.epochs,
                        batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay, clip=args.clip,
                        warmup_steps=args.warmup_steps, seed=args.seed, device=args.device, threads=args.threads,
                        shortlist_extra_ids=extra_ids, log=lambda line: print(line, flush=True),
                        **({} if args.vocab_size is None else {"vocab_size": args.vocab_size}))
    return {key: value for key, value in summary.items() if key != "loss_curve"}


def _config(args: argparse.Namespace) -> dict:
    from .config import write_drafter_config
    return write_drafter_config(base=args.base, out=args.out, model=args.model, acceptance=args.acceptance,
                                gru=args.gru, shortlist=args.shortlist, name=args.name, revision=args.revision,
                                stop_token_ids=args.stop_token_ids)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "config" and (args.gru is None) != (args.shortlist is None):
        parser.error("--gru and --shortlist are given together")
    summary = {"acceptance": _acceptance, "gru": _gru, "config": _config}[args.command](args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
