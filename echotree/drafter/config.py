"""Drafter configuration: one YAML file per target model (see ``configs/``).

    version: 1
    target:    {model, tokenizer_sha256, max_model_len, stop_token_ids}
    draft:     {num_draft_tokens: 15, dummy_token}
    echo:      {enabled, max_episodes, max_episode_tokens}          # drafting from intra-task history
    mix:       {echo_prefix_nodes: 8}
    gru:       {enabled, chain_length, num_alternatives, context_window, empty_context_token, mode, cuda_graph,
                batched, bf16_readout}                               # drafting from cross-task history
    resume:    {chain, memory}                                       # draft recycling, both on by default
    artifacts: {acceptance_rates: {path, sha256, table_sha256}, pass_costs: {path, sha256},
                gru: {path, sha256}, shortlist: {path, sha256}}

Artifact paths are relative to the YAML file. Constants that are compiled into the retrieval kernels or fixed
by the acceptance table's bin schema (pool size, continuation length, match window, bin edges) need not be
listed; when a file does list them, ``load_config`` checks that they agree with the code.
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import bins, kernels, memory


@dataclass(frozen=True)
class Artifact:
    path: str
    sha256: str


@dataclass(frozen=True)
class DrafterConfig:
    max_model_len: int
    stop_token_ids: tuple
    tokenizer_sha256: str
    num_draft_tokens: int
    dummy_token: int
    max_episodes: int
    max_episode_tokens: int
    echo_prefix_nodes: int
    use_echo: bool
    use_student: bool
    chain_length: int
    num_alternatives: int
    context_window: int
    empty_context_token: int
    prior: Artifact
    prior_table_sha256: str
    costs: Artifact
    student: Artifact
    student_mode: str = "exact"          # one of student.MODES
    student_bf16_readout: bool = False
    student_cuda_graph: bool = False
    shortlist: Artifact = None           # token ids of the GRU's output layer
    resume_chain: bool = True            # a cancelled trial's tokens are offered first, as chains
    resume_memory: bool = True           # ... and count as one more response of the restarted call's history
    student_batched: bool = True         # several requests per pass: one batched GRU forward for all of them


def _check(name, actual, expected):
    if actual != expected:
        raise ValueError(f"config {name}={actual!r} differs from the compiled value {expected!r}")


def load_config(path):
    path = Path(path)
    doc = yaml.safe_load(path.read_text())
    if doc.get("version") != 1:
        raise ValueError("unsupported drafter config version")
    echo, draft, mix = doc.get("echo") or {}, doc.get("draft") or {}, doc.get("mix") or {}
    student = doc.get("gru") or {}
    art = doc["artifacts"]
    compiled = dict(pool_size=kernels.POOL_SIZE, max_continuation=kernels.MAX_CONTINUATION,
                    match_window=kernels.MATCH_WINDOW, memory_pad=kernels.MEMORY_PAD,
                    live_category=kernels.LIVE_CATEGORY, reply_category=memory.REPLY_CATEGORY)
    for name, value in compiled.items():
        if name in echo:
            _check(f"echo.{name}", echo[name], value)
    listed = echo.get("bins") or {}
    for name, edges in bins.EDGES.items():
        if name in listed:
            _check(f"echo.bins.{name}", listed[name], edges)
    if "categories" in listed:
        _check("echo.bins.categories", listed["categories"], int(bins.NCAT))
    if "m_shrink" in listed:
        _check("echo.bins.m_shrink", float(listed["m_shrink"]), bins.M_SHRINK)
    if "schema_sha256" in listed:
        _check("echo.bins.schema_sha256", listed["schema_sha256"], bins.BIN_SCHEMA_SHA256)
    use_echo, use_student = echo.get("enabled", True), student.get("enabled", True)
    if not use_echo and not use_student:
        raise ValueError("at least one of echo.enabled and gru.enabled is required")
    if draft.get("num_draft_tokens", 15) != 15:
        raise ValueError("draft.num_draft_tokens must be 15: the speculation tree has 15 draft nodes")
    batched = student.get("batched", True)
    if type(batched) is not bool:
        raise ValueError("gru.batched must be true or false")

    def artifact(name, required=True):
        entry = art.get(name)
        if entry is None:
            if required:
                raise ValueError(f"config artifacts.{name} is required")
            return None
        location = Path(entry["path"])
        return Artifact(str(location if location.is_absolute() else (path.parent / location).resolve()),
                        entry["sha256"])

    resume = doc.get("resume") or {}
    return DrafterConfig(
        max_model_len=doc["target"]["max_model_len"],
        stop_token_ids=tuple(doc["target"]["stop_token_ids"]),
        tokenizer_sha256=doc["target"]["tokenizer_sha256"],
        num_draft_tokens=draft.get("num_draft_tokens", 15),
        dummy_token=draft.get("dummy_token", 0),
        max_episodes=echo.get("max_episodes", 64),
        max_episode_tokens=echo.get("max_episode_tokens", 1 << 20),
        echo_prefix_nodes=mix.get("echo_prefix_nodes", 8),
        use_echo=use_echo,
        use_student=use_student,
        chain_length=student.get("chain_length", 4),
        num_alternatives=student.get("num_alternatives", 64),
        context_window=student.get("context_window", 64),
        empty_context_token=student.get("empty_context_token", 151643),
        prior=artifact("acceptance_rates"),
        prior_table_sha256=art["acceptance_rates"]["table_sha256"],
        costs=artifact("pass_costs"),
        student=artifact("gru", required=use_student),
        student_mode=student.get("mode", "exact"),
        student_bf16_readout=student.get("bf16_readout", False),
        student_cuda_graph=student.get("cuda_graph", False),
        shortlist=artifact("shortlist", required=False),
        resume_chain=bool(resume.get("chain", True)),
        resume_memory=bool(resume.get("memory", True)),
        student_batched=batched,
    )
