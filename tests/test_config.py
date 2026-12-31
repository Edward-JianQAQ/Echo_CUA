"""The drafter configuration and the trained files it names.

* the configurations in ``configs/`` load, and the small trained files in ``assets/`` match their checksums;
* artifact paths are relative to the configuration file; omitted sections take their defaults;
* constants that are compiled into the retrieval kernels are checked when a configuration lists them;
* a file that does not match its checksum is refused;
* the acceptance-rate file: its fields, and the three-level smoothing of the counts into rates;
* the pass-cost table: the costs of the draft lengths 0..15.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import CallParams, Drafter, TreeSpec, bins, load_config  # noqa: E402
from echotree.drafter.costs import CostTable  # noqa: E402
from echotree.drafter.prior import load_static_table, smooth_counts, table_sha256  # noqa: E402

STOP = fakes.STOP


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def minimal(**sections):
    """The least a drafter configuration must say, plus ``sections``."""
    doc = dict(version=1,
               target=dict(model="some/model", tokenizer_sha256="0" * 64, max_model_len=32768, stop_token_ids=[STOP]),
               artifacts=dict(acceptance_rates=dict(path="rates.npz", sha256="a" * 64, table_sha256="b" * 64),
                              pass_costs=dict(path="costs.json", sha256="c" * 64),
                              gru=dict(path="gru.safetensors", sha256="d" * 64)))
    doc.update(sections)
    return doc


def load(*docs):
    """Load configuration documents written into one folder (one document: its configuration, else a list)."""
    with tempfile.TemporaryDirectory() as folder:
        configs = []
        for number, doc in enumerate(docs):
            path = Path(folder) / f"drafter-{number}.yaml"
            path.write_text(yaml.safe_dump(doc))
            configs.append(load_config(path))
    return configs[0] if len(configs) == 1 else configs


# ---- the configurations and small files of the repository -----------------------------------------------------------
def test_shipped_configs_and_their_small_files():
    for path in fakes.CONFIGS:
        config = load_config(path)
        assert config.num_draft_tokens == 15 and config.max_model_len == 32768 and config.stop_token_ids
        assert config.use_echo and config.use_student and config.echo_prefix_nodes == 8
        assert (config.chain_length, config.num_alternatives, config.context_window) == (4, 64, 64)
        assert config.student_mode == "exact" and not config.student_cuda_graph and not config.student_batched
        assert config.resume_chain and config.resume_memory
        for artifact in (config.prior, config.costs, config.shortlist):
            assert Path(artifact.path).is_absolute() and digest(artifact.path) == artifact.sha256, artifact.path
        assert Path(config.student.path).is_absolute() and config.student.path.endswith(".safetensors")
        # without the GRU drafter, the small files are all a drafter needs
        drafter = Drafter.from_config(path, use_student=False)
        assert drafter.student is None and drafter.use_echo
        table = drafter.table
        assert table.shape == (bins.NBIN,) and not table.flags.writeable and table.min() >= 0 and table.max() <= 1
        assert table_sha256(table) == config.prior_table_sha256
        rows = {row["query_tokens"]: row for row in json.loads(Path(config.costs.path).read_text())["rows"]
                if row["kernel"] == "tree"}
        one, sixteen = rows[1]["cost_ar"], rows[16]["cost_ar"]
        assert drafter.base_cost.tolist() == [one] + [sixteen] * 15 and 0 < one < sixteen
        assert drafter.accept_cost[0] == (one + rows[1]["accepted_token_cost_ar"]) - one
        request = CallParams(max_tokens=2048, stop_ids=config.stop_token_ids)
        response = tuple(range(1000, 1040)) + (config.stop_token_ids[0],)
        assert drafter.finish_call(drafter.begin_call("ep", request, prompt_len=100), response) == response
        call = drafter.begin_call("ep", request, prompt_len=100)
        draft = drafter.propose(call, response[:10])
        assert isinstance(draft, TreeSpec) and draft.tok[1] == response[10]


def test_artifact_paths_are_relative_to_the_config_file():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder).resolve()
        (folder / "configs").mkdir()
        doc = minimal()
        doc["artifacts"]["acceptance_rates"]["path"] = "../assets/model/rates.npz"
        doc["artifacts"]["pass_costs"]["path"] = str(folder / "elsewhere" / "costs.json")
        doc["artifacts"]["shortlist"] = dict(path="shortlist.json", sha256="e" * 64)
        (folder / "configs" / "drafter.yaml").write_text(yaml.safe_dump(doc))
        config = load_config(folder / "configs" / "drafter.yaml")
        assert config.prior.path == str(folder / "assets" / "model" / "rates.npz")
        assert config.costs.path == str(folder / "elsewhere" / "costs.json")          # an absolute path is kept
        assert config.student.path == str(folder / "configs" / "gru.safetensors")
        assert config.shortlist.path == str(folder / "configs" / "shortlist.json")
        checksums = (config.prior.sha256, config.prior_table_sha256, config.shortlist.sha256)
        assert checksums == ("a" * 64, "b" * 64, "e" * 64)


def test_defaults_of_omitted_sections():
    config = load(minimal())
    assert (config.num_draft_tokens, config.dummy_token, config.echo_prefix_nodes) == (15, 0, 8)
    assert (config.max_episodes, config.max_episode_tokens) == (64, 1 << 20)
    assert config.use_echo and config.use_student and config.student_batched
    assert (config.chain_length, config.num_alternatives, config.context_window) == (4, 64, 64)
    assert (config.student_mode, config.student_bf16_readout, config.student_cuda_graph) == ("exact", False, False)
    assert config.shortlist is None and config.resume_chain and config.resume_memory
    assert config.stop_token_ids == (STOP,) and config.tokenizer_sha256 == "0" * 64
    custom = load(minimal(draft=dict(dummy_token=3), echo=dict(max_episodes=4, max_episode_tokens=5000),
                          mix=dict(echo_prefix_nodes=5), resume=dict(chain=False),
                          gru=dict(chain_length=3, num_alternatives=32, context_window=48, mode="block",
                                   bf16_readout=True, cuda_graph=True, empty_context_token=7)))
    assert (custom.dummy_token, custom.max_episodes, custom.max_episode_tokens) == (3, 4, 5000)
    assert (custom.echo_prefix_nodes, custom.chain_length, custom.num_alternatives) == (5, 3, 32)
    assert (custom.context_window, custom.empty_context_token) == (48, 7)
    assert (custom.student_mode, custom.student_bf16_readout, custom.student_cuda_graph) == ("block", True, True)
    assert (custom.resume_chain, custom.resume_memory) == (False, True)
    assert load(minimal(resume=dict(memory=False))).resume_memory is False


def test_compiled_constants_are_checked_when_listed():
    listed = dict(pool_size=64, max_continuation=64, match_window=32, memory_pad=72, live_category=3, reply_category=2,
                  bins=dict({name: list(edges) for name, edges in bins.EDGES.items()}, categories=4, m_shrink=20.0,
                            schema_sha256=bins.BIN_SCHEMA_SHA256))
    assert load(minimal(echo=listed)).use_echo
    for name, value in (("pool_size", 32), ("max_continuation", 48), ("match_window", 16), ("memory_pad", 64),
                        ("live_category", 1), ("reply_category", 1)):
        error = fakes.raises(ValueError, load, minimal(echo={**listed, name: value}))
        assert name in str(error)
    for name, value in (("depth", bins.EDGES["depth"][:-1] + [128]), ("rank", [0, 1, 2]), ("categories", 5),
                        ("m_shrink", 10.0), ("schema_sha256", "0" * 64)):
        error = fakes.raises(ValueError, load, minimal(echo={**listed, "bins": {**listed["bins"], name: value}}))
        assert name in str(error)


def test_batched_gru_flag():
    # one GRU forward for all requests of a pass (max_num_seqs > 1): ``gru.batched``, on by default
    first, second = load(minimal(gru=dict(mode="stream", chain_length=3)), minimal(gru=dict(mode="stream", chain_length=3)))
    assert first == second and first.student_mode == "stream" and first.chain_length == 3 and first.student_batched
    assert load(minimal(gru=dict(mode="stream", batched=False))).student_batched is False
    fakes.raises(ValueError, load, minimal(gru=dict(batched="yes")))


def test_refused_configurations():
    fakes.raises(ValueError, load, minimal(version=2))
    fakes.raises(ValueError, load, minimal(draft=dict(num_draft_tokens=7)))
    fakes.raises(ValueError, load, minimal(echo=dict(enabled=False), gru=dict(enabled=False)))
    for name in ("acceptance_rates", "pass_costs", "gru"):
        doc = minimal()
        del doc["artifacts"][name]
        error = fakes.raises(ValueError, load, doc)
        assert name in str(error)
    retrieval_only = minimal(gru=dict(enabled=False))           # no GRU drafter: its file need not be named
    del retrieval_only["artifacts"]["gru"]
    config = load(retrieval_only)
    assert config.use_echo and not config.use_student and config.student is None
    assert not load(minimal(echo=dict(enabled=False))).use_echo


# ---- checksums ------------------------------------------------------------------------------------------------------
def test_files_are_checked_against_their_checksums():
    with tempfile.TemporaryDirectory() as folder:
        path, doc = fakes.tiny_drafter_config(folder)       # the shipped small files and a tiny GRU drafter
        drafter = Drafter.from_config(path)
        assert drafter.student.mode == "stream" and len(drafter.student.ids) == 200
        call = drafter.begin_call("ep", fakes.call_params(), prompt_len=100)
        fakes.check_tree(drafter.propose(call, (1000, 1003, 1006)))
        changed = Path(folder) / "changed.yaml"

        def write_changed(*places):
            other = json.loads(json.dumps(doc))
            for section, name, key in places:
                (other[section][name] if name else other[section])[key] = "0" * 64
            changed.write_text(yaml.safe_dump(other))

        def refusal(section, name, key, **options):
            write_changed((section, name, key))
            return str(fakes.raises(ValueError, Drafter.from_config, changed, **options))
        for name in ("acceptance_rates", "pass_costs", "gru", "shortlist"):
            assert "SHA256 mismatch" in refusal("artifacts", name, "sha256"), name
        assert "SHA256 mismatch" in refusal("artifacts", "acceptance_rates", "table_sha256")
        assert "tokenizer" in refusal("target", None, "tokenizer_sha256")
        # verify=False skips the checksums of the smoothed table, the GRU drafter and the shortlist only
        for name in ("acceptance_rates", "pass_costs"):
            assert "SHA256 mismatch" in refusal("artifacts", name, "sha256", verify=False), name
        write_changed(("artifacts", "acceptance_rates", "table_sha256"), ("artifacts", "gru", "sha256"),
                      ("artifacts", "shortlist", "sha256"))
        assert Drafter.from_config(changed, verify=False).student is not None


# ---- the acceptance-rate file ---------------------------------------------------------------------------------------
def test_acceptance_rate_file_format():
    config = load_config(fakes.CONFIGS[0])
    with np.load(config.prior.path, allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rates.npz"

        def table(**changes):
            np.savez(path, **{**fields, **changes})
            return load_static_table(path, sha256=digest(path))
        assert table_sha256(table()) == config.prior_table_sha256
        assert "SHA256 mismatch" in str(fakes.raises(ValueError, load_static_table, path, sha256="0" * 64))
        fakes.raises(ValueError, load_static_table, path, sha256=digest(path), table_sha256_expected="0" * 64)
        fakes.raises(ValueError, load_static_table, path, sha256=digest(path), tokenizer_sha256="f" * 64)
        load_static_table(path, sha256=digest(path), tokenizer_sha256=config.tokenizer_sha256)
        counts = fields["counts"]
        for changes in (dict(extra=np.int64(1)), dict(schema_version=np.int64(2)),
                        dict(bin_schema_sha256=np.str_("0" * 64)), dict(counts=counts[:-1]),
                        dict(counts=counts.astype(np.float64)), dict(counts=-counts)):
            fakes.raises(ValueError, table, **changes)


def test_counts_are_smoothed_over_three_levels():
    """The rate of a bin is (accepted + 20 * rate of its group) / (nodes + 20); the group of a bin is the bins with
    its depth, match, sharing and pool features; the group of that group, the bins with its depth and match; and the
    rate behind those is the overall acceptance rate."""
    def bin_of(depth, match, members, pool, rank, source):
        return int(bins.node_bin(depth, match, members, pool, rank, source))
    a, b = bin_of(1, 2, 1, 1, 0, 2), bin_of(1, 2, 1, 1, 1, 2)      # one group
    c = bin_of(1, 2, 2, 1, 0, 2)                                   # another group with the same depth and match
    empty_in_group, empty_elsewhere = bin_of(1, 2, 1, 1, 0, 3), bin_of(5, 0, 1, 1, 0, 2)
    counts = np.zeros((bins.NBIN, 2), dtype=np.int64)
    counts[a], counts[b], counts[c] = (10, 30), (5, 5), (20, 0)    # (rejected, accepted)
    overall = 35 / 70
    depth_match = (35 + 20 * overall) / (70 + 20)
    group = (35 + 20 * depth_match) / (50 + 20)
    other_group = (0 + 20 * depth_match) / (20 + 20)
    want = {a: (30 + 20 * group) / (40 + 20), b: (5 + 20 * group) / (10 + 20), c: (0 + 20 * other_group) / (20 + 20),
            empty_in_group: group, empty_elsewhere: overall}
    table = smooth_counts(counts)
    assert table.shape == (bins.NBIN,) and len(want) == 5
    for index, rate in want.items():
        assert abs(table[index] - rate) < 1e-12, (index, table[index], rate)
    assert table[a] > table[b] > table[c] and np.all(smooth_counts(np.zeros_like(counts)) == 0)
    fakes.raises(ValueError, smooth_counts, counts[:, :1])
    fakes.raises(ValueError, smooth_counts, counts.astype(np.float32))


# ---- the pass costs -------------------------------------------------------------------------------------------------
def cost_document(**changes):
    rows = [dict(kernel="tree", query_tokens=queries, cost_ar=1.0 + queries / 100, accepted_token_cost_ar=0.001)
            for queries in range(1, 17)]
    return {**dict(schema_version=1, context_tokens=9000, rows=rows), **changes}


def test_pass_costs():
    costs = CostTable(cost_document())
    one, eight, sixteen = (1.0 + queries / 100 for queries in (1, 8, 16))
    base, per_accepted = costs.prices("tree", 15)
    assert base == [one] + [sixteen] * 15                           # no draft: 1 query; any draft: all 16
    assert per_accepted == [(one + 0.001) - one] + [(sixteen + 0.001) - sixteen] * 15
    assert costs.lookup("tree", 8) == eight and costs.lookup("tree", 8, 3) == eight + 3 * 0.001
    rows = cost_document()["rows"]
    for changes in (dict(schema_version=2), dict(context_tokens=100),
                    dict(rows=rows + rows[:1]), dict(rows=[{**rows[0], "cost_ar": 0.0}]),
                    dict(rows=[{**rows[0], "accepted_token_cost_ar": -1.0}]),
                    dict(rows=[{**rows[0], "query_tokens": 0}]),
                    dict(rows=[{**rows[0], "cost_ar": float("nan")}])):
        fakes.raises(ValueError, CostTable, cost_document(**changes))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "costs.json"
        path.write_text(json.dumps(cost_document()))
        assert CostTable.load(path).rows == CostTable.load(path, sha256=digest(path)).rows == costs.rows
        assert "SHA256 mismatch" in str(fakes.raises(ValueError, CostTable.load, path, sha256="0" * 64))


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
