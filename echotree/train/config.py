"""Drafter configuration for newly built offline components.

``write_drafter_config`` copies an existing drafter YAML (same drafting settings, same pass costs)
and points it at a target model's own files: the acceptance rates with their SHA-256 and the digest
of the smoothed table, the GRU drafter and its shortlist with their SHA-256, the model name, its
stop token ids when given, and the tokenizer digest stored with the acceptance rates. Before the
file is written, a drafter is built from it on the CPU, which loads every file and checks every digest.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import yaml

from echotree.drafter import Drafter
from echotree.drafter import prior as drafter_prior

from .trajectories import file_sha256


class _Dumper(yaml.SafeDumper):
    """Block mappings; lists of numbers on one line, as in the hand-written drafter configurations."""


def _represent_list(dumper, values):
    flat = all(isinstance(value, (int, float)) for value in values)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", values, flow_style=flat)


_Dumper.add_representer(list, _represent_list)


def _artifact(path) -> dict:
    return {"path": str(Path(path).resolve()), "sha256": file_sha256(path)}


def write_drafter_config(*, base, out, model: str, acceptance, gru=None, shortlist=None, name: str | None = None,
                         revision: str | None = None, stop_token_ids: Iterable[int] | None = None) -> dict:
    """Write the drafter YAML ``out`` for ``model`` from the ``base`` YAML and the built files.

    ``gru`` and ``shortlist`` are given together; without them the configuration drafts from
    intra-task history only (``gru.enabled: false``).
    ``name`` defaults to ``echotree-<model name>``. ``revision`` records the model revision; without
    it the entry of the base configuration is dropped when the model changes. ``stop_token_ids`` are
    the token ids that end a response of the model; without them those of the base configuration
    stay. Returns the digests.
    """
    if (gru is None) != (shortlist is None):
        raise ValueError("gru and shortlist are given together")
    base = Path(base).resolve()
    doc = yaml.safe_load(base.read_text(encoding="utf-8"))
    with np.load(acceptance, allow_pickle=False) as data:
        tokenizer_id = str(json.loads(str(data["metadata_json"].item()))["tokenizer_id"])
        table_sha256 = drafter_prior.table_sha256(drafter_prior.smooth_counts(data["counts"]))
    target = doc["target"]
    if revision is not None:
        target["revision"] = revision
    elif target.get("model") != model:
        target.pop("revision", None)
    target["model"] = model
    target["tokenizer_sha256"] = tokenizer_id.rsplit(":", 1)[-1]
    if stop_token_ids is not None:
        target["stop_token_ids"] = [int(token) for token in stop_token_ids]
    doc["name"] = name or "echotree-" + model.rsplit("/", 1)[-1].lower()
    doc.setdefault("gru", {})["enabled"] = gru is not None
    artifacts = doc["artifacts"]
    costs = artifacts["pass_costs"]             # kept from the base; its path is relative to the base file
    costs["path"] = str((base.parent / costs["path"]).resolve())
    artifacts["acceptance_rates"] = {**_artifact(acceptance), "table_sha256": table_sha256}
    artifacts.pop("gru", None)
    artifacts.pop("shortlist", None)
    if gru is not None:
        artifacts["gru"] = _artifact(gru)
        artifacts["shortlist"] = _artifact(shortlist)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = (f"# EchoTree drafter configuration for {model}, written by `python -m echotree.train config`.\n"
            + yaml.dump(doc, Dumper=_Dumper, sort_keys=False, width=120))
    unchecked = out.with_name(out.name + ".tmp")
    unchecked.write_text(text, encoding="utf-8")
    try:
        Drafter.from_config(unchecked, device="cpu")
        os.replace(unchecked, out)
    finally:
        unchecked.unlink(missing_ok=True)
    digests = {"file": str(out), "model": model, "tokenizer_sha256": target["tokenizer_sha256"],
               "acceptance_sha256": artifacts["acceptance_rates"]["sha256"], "table_sha256": table_sha256}
    if gru is not None:
        digests.update(gru_sha256=artifacts["gru"]["sha256"], shortlist_sha256=artifacts["shortlist"]["sha256"])
    return digests
