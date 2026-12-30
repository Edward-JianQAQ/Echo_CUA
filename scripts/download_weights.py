"""Download the trained GRU drafters from the Hugging Face Hub into ``assets/`` and check their SHA-256.

    python scripts/download_weights.py                 # every supported model
    python scripts/download_weights.py opencua-7b      # one model

Each file lands at ``assets/<model>/gru-drafter.safetensors``, where ``configs/drafter-<model>.yaml`` expects
it, and is compared with the checksum in that config.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "HideOnBush/EchoCUA"
MODELS = ("opencua-7b", "gui-owl-7b")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected(model):
    """(target path, SHA-256) of the model's GRU file, from its drafter config."""
    config_path = ROOT / "configs" / f"drafter-{model}.yaml"
    entry = yaml.safe_load(config_path.read_text())["artifacts"]["gru"]
    return (config_path.parent / entry["path"]).resolve(), entry["sha256"]


def download(model, repo_id=REPO_ID, revision=None):
    from huggingface_hub import hf_hub_download
    target, digest = expected(model)
    if target.exists() and sha256(target) == digest:
        print(f"{model}: already present ({target})")
        return target
    cached = hf_hub_download(repo_id=repo_id, filename=f"{model}/gru-drafter.safetensors", revision=revision)
    if sha256(cached) != digest:
        raise SystemExit(f"{model}: the downloaded file does not match the checksum in configs/drafter-{model}.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, target)
    print(f"{model}: {target}")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", metavar="MODEL",
                        help=f"models to fetch: {', '.join(MODELS)} (default: all)")
    parser.add_argument("--repo-id", default=REPO_ID, help=f"Hugging Face repository (default {REPO_ID})")
    parser.add_argument("--revision", help="repository revision (default: the latest)")
    args = parser.parse_args(argv)
    for model in args.models:
        if model not in MODELS:
            parser.error(f"unknown model {model!r} (choose from {', '.join(MODELS)})")
    for model in args.models or MODELS:
        download(model, args.repo_id, args.revision)
    return 0


if __name__ == "__main__":
    sys.exit(main())
