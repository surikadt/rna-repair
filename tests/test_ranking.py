import gzip
import io
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from rna_repair.core.candidate_pools import checksum, generate, load, save
from rna_repair.core.folding import Fold, fold
from rna_repair.core.heuristics import Oracle, Ranking, search
from rna_repair.core.problem import Instance
from rna_repair.models.ranking_features import FEATURE_NAMES, extract


def example() -> Instance:
    return Instance("pool", "pool", "component", "CCAAAGG", "((...))", frozenset({2, 3, 4}))


def test_saved_pools_roundtrip_and_reject_tampering(tmp_path: Path) -> None:
    instance = example()
    pools = generate(instance, 17, 5)
    save(tmp_path / "pool", pools)
    assert load(tmp_path / "pool", instance, 17, 5) == pools
    with pytest.raises(ValueError, match="inputs"):
        load(tmp_path / "pool", replace(instance, id="wrong"), 17, 5)
    path = tmp_path / "pool/pools.json.gz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Changed"):
        load(tmp_path / "pool", instance, 17, 5)


def test_rehashed_invalid_edits_are_rejected(tmp_path: Path) -> None:
    pools = generate(example(), 17, 5)
    directory = tmp_path / "pool"
    save(directory, pools)
    path = directory / "pools.json.gz"
    with gzip.open(path, "rt") as stream:
        row = json.load(stream)
    row["shells"][0]["candidates"][0]["edits"] = [[2, "C"]]
    with gzip.open(path, "wt") as stream:
        json.dump(row, stream)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["payload_sha256"] = checksum(path)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="edits"):
        load(directory, example(), 17, 5)


@pytest.mark.parametrize("budget", [1, 8, 32, 128])
@pytest.mark.parametrize("cap", [5, 100])
def test_saved_pool_energy_has_identical_events_and_results(budget: int, cap: int) -> None:
    instance = example()
    old_trace, new_trace = io.StringIO(), io.StringIO()
    old = search(instance, "energy", budget, 3, cap, 17, old_trace)
    pools = generate(instance, 17, cap)
    new = search(instance, "energy", budget, 3, cap, 17, new_trace, pools=pools)
    assert old_trace.getvalue() == new_trace.getvalue()
    timing = {"fold_seconds", "wall_seconds", "overhead_seconds", "energy_seconds"}
    assert {k: v for k, v in asdict(old).items() if k not in timing} == {
        k: v for k, v in asdict(new).items() if k not in timing
    }


def test_features_reconstruct_energy_and_do_not_query_candidate_mfe() -> None:
    instance = example()
    oracle = Oracle(instance.id, "energy", 1, io.StringIO())
    ranking = Ranking(instance, oracle.get(instance.damaged), oracle)
    for shell in generate(instance, 17, 100).shells:
        for edits in shell:
            features = extract(ranking, edits)
            assert len(features.values()) == len(FEATURE_NAMES) == 6
            assert features.energy_key(edits) == ranking.energy(edits)
    assert oracle.calls == 1
    assert all("label" not in name and "component" not in name for name in FEATURE_NAMES)


def test_inapplicable_gap_has_finite_value(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = Instance("gap", "gap", "train", "GGGAAACCC", ".........", frozenset({3, 4, 5}))
    oracle = Oracle(instance.id, "energy", 1, io.StringIO())
    ranking = Ranking(instance, Fold("(((...)))", -1), oracle)
    features = extract(ranking, ((0, "A"),))
    assert features.killed_gained_pairs == 1
    assert features.reference_gap == 0
    assert features.gap_valid == 0
    assert oracle.calls == 0


def test_scorer_cannot_change_pool_membership() -> None:
    instance = example()
    with pytest.raises(ValueError, match="permutation"):
        search(
            instance,
            "boosted",
            32,
            3,
            100,
            17,
            io.StringIO(),
            pools=generate(instance, 17, 100),
            order_candidates=lambda ranking, candidates: [],
        )


def test_saved_pool_nondisruptive_and_obstructed_cases() -> None:
    for sequence, target, frozen in (
        ("AAAAAAA", fold("AAAAAAA").structure, frozenset({1, 2, 3})),
        ("AAAAAAA", "(.....)", frozenset({0, 1, 6})),
    ):
        instance = Instance("case", "case", "train", sequence, target, frozen)
        result = search(
            instance, "energy", 32, 3, 10, 17, io.StringIO(), pools=generate(instance, 17, 10)
        )
        assert result.folds == 1
        assert result.success == (target == fold(sequence).structure)


def test_feature_ordering_replays_energy_with_identical_oracle_events() -> None:
    from rna_repair.models.ranking_pilot import CandidateOrder

    instance = example()
    old_trace, new_trace = io.StringIO(), io.StringIO()
    search(instance, "energy", 32, 3, 100, 17, old_trace)
    scores = io.StringIO()
    search(
        instance,
        "energy",
        32,
        3,
        100,
        17,
        new_trace,
        pools=generate(instance, 17, 100),
        order_candidates=CandidateOrder(None, scores),
    )
    assert new_trace.getvalue() == old_trace.getvalue()
    assert json.loads(scores.getvalue().splitlines()[0])["score_kind"] == "energy_key"


def test_fit_worker_uses_only_fit_counts_and_disables_random_validation(tmp_path: Path) -> None:
    import numpy as np

    from rna_repair.models.ranking_pilot import fit_worker

    config = {"threads": 1, "model": {"max_iter": 2, "early_stopping": False, "random_state": 17}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    np.savez(
        tmp_path / "fit-features.npz",
        features=np.zeros((20, 6)),
        labels=np.asarray([True] * 4 + [False] * 16),
    )
    fit_worker(tmp_path)
    training = json.loads((tmp_path / "training.json").read_text())
    assert training["positive_weight"] == 2.5
    assert training["negative_weight"] == 0.625
    assert training["parameters"]["early_stopping"] is False
    assert training["model_sha256"] == checksum(tmp_path / "model.pkl")


def test_summary_rejects_missing_pairs_and_bootstraps_components(tmp_path: Path) -> None:
    from rna_repair.models.ranking_pilot import summarize

    config = {
        "proposal_seeds": [1, 2],
        "budgets": [32],
        "bootstrap_seed": 17,
        "bootstrap_replicates": 100,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "dev-instances.json").write_text(json.dumps([{"id": "a"}, {"id": "b"}]))
    rows = [
        {
            "instance_id": parent,
            "component": "one-related-component",
            "seed": seed,
            "method": method,
            "budget": 32,
            "folds": 3,
            "disruptive": True,
            "success": method == "boosted",
        }
        for parent in ("a", "b")
        for seed in (1, 2)
        for method in ("energy", "boosted")
    ]
    result = tmp_path / "results.jsonl"
    result.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summarize(tmp_path)
    contrast = json.loads((tmp_path / "summary.json").read_text())["paired_disruptive"][0]
    assert contrast["parents"] == 2
    assert contrast["components"] == 1
    assert contrast["boosted_minus_energy"] == 1.0
    assert contrast["component_95_interval"] == [1.0, 1.0]
    result.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]))
    with pytest.raises(ValueError, match="paired evaluation"):
        summarize(tmp_path)


def test_mlp_scaler_and_weights_are_fit_only(tmp_path: Path) -> None:
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    from rna_repair.models.ranking_pilot import fit_worker

    x = np.arange(120).reshape(20, 6)
    config = {
        "learner": "mlp",
        "threads": 1,
        "model": {
            "hidden_layer_sizes": [4],
            "max_iter": 2,
            "early_stopping": False,
            "random_state": 17,
            "batch_size": 20,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    np.savez(
        tmp_path / "fit-features.npz", features=x, labels=np.asarray([True] * 4 + [False] * 16)
    )
    with pytest.warns(ConvergenceWarning):
        fit_worker(tmp_path)
    info = json.loads((tmp_path / "training.json").read_text())
    assert info["positive_weight"] == 2.5
    assert info["scaling"]["fit_rows"] == 20
    assert info["scaling"]["mean"] == x.mean(axis=0).tolist()
    assert info["parameters"]["early_stopping"] is False
