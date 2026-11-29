import csv
import gzip
import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

import rna_repair.evaluation.evaluation_data as evaluation_data
import rna_repair.evaluation.evaluation_launch as launcher
import rna_repair.evaluation.evaluation_results as results_module
import rna_repair.evaluation.frozen_evaluation as evaluator
from rna_repair.core.candidate_pools import checksum
from rna_repair.core.folding import fold
from rna_repair.evaluation.evaluation_data import (
    SelectedOriginal,
    access_guard,
    damage,
    originals,
    select_cohort,
)
from rna_repair.evaluation.evaluation_results import audit_master, summarize


@pytest.fixture
def rehearsal_inputs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sequence_id", "sequence", "target_structure", "source_component"])
        for name, sequence in (
            ("toy0", "GCGCGCGC" + "A" * 34 + "GCGCGCGC"),
            ("nondisruptive", "A" * 50),
        ):
            writer.writerow([name, sequence, fold(sequence).structure, "family1"])
    (tmp_path / "components.csv").write_text(
        "source_component,full_component,split\nfamily1,component1,train\n"
    )
    (tmp_path / "frozen.json").write_text(
        json.dumps(
            {
                "seed": 20261013,
                "length": [50, 150],
                "frozen_mutations": 3,
                "protocol": "joint-uniform A",
                "maximum_repairs": 3,
                "per_original_damage_draws": 1,
            }
        )
    )
    spec: dict[str, Any] = {"reservation": "train", "sealed": False}
    for name, filename in (
        ("source_pool", "source.csv"),
        ("component_map", "components.csv"),
        ("frozen_problem", "frozen.json"),
    ):
        spec[name] = {"path": filename, "sha256": checksum(tmp_path / filename)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(spec))
    source_run = tmp_path / "fitted"
    source_run.mkdir()
    (source_run / "artifacts.sha256.json").write_text("{}\n")
    model = HistGradientBoostingClassifier(
        max_iter=2, min_samples_leaf=1, early_stopping=False, random_state=1
    ).fit(np.zeros((4, 14)), [0, 1, 0, 1])
    checkpoint = source_run / "model.pkl"
    checkpoint.write_bytes(pickle.dumps(model))
    methods = {
        m: {
            "source": str(source_run),
            "source_artifact_manifest_sha256": checksum(source_run / "artifacts.sha256.json"),
            "checkpoint": str(checkpoint) if m in ("feedback", "feedback_static") else None,
            "checkpoint_sha256": checksum(checkpoint)
            if m in ("feedback", "feedback_static")
            else None,
        }
        for m in evaluator.METHODS
    }
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "version": "formal-protocol-v1",
                "model_refitting": False,
                "methods": methods,
                "budgets": [32, 128, 512],
                "proposal_seeds": [20261013, 20261014, 20261015],
                "pool_cap_per_shell": 4096,
                "feedback_refresh_failed_queries": 8,
                "code_sha256": {},
            }
        )
    )
    return manifest, registry


def test_reserved_guard_runs_before_any_source_or_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Reserved inputs/folds were accessed before initiation")

    monkeypatch.setattr(evaluator, "originals", forbidden)
    monkeypatch.setattr(evaluator, "fold", forbidden)
    with pytest.raises(ValueError, match="explicit recorded"):
        evaluator.prepare(
            tmp_path / "runs", reservation="validation", registry=tmp_path / "missing"
        )
    with pytest.raises(ValueError, match="explicit recorded"):
        originals(tmp_path / "missing", "test")
    with pytest.raises(ValueError, match="excluded"):
        access_guard("quarantine", tmp_path / "missing", None, None)
    run = next((tmp_path / "runs").iterdir())
    assert json.loads((run / "status.json").read_text())["status"] == "failed"


def test_validation_initiation_cannot_authorize_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = tmp_path / "registry.json"
    evaluator.write(registry, {"execution_scope": ["validation"]})
    initiation = tmp_path / "initiation.json"
    evaluator.write(
        initiation,
        {
            "registry_sha256": checksum(registry),
            "reservations": ["validation"],
            "user_instruction": "Run validation only; test stays sealed",
        },
    )
    with pytest.raises(ValueError, match="pinned validation-only readiness"):
        access_guard("validation", registry, initiation, None)
    readiness = tmp_path / "readiness.json"
    evaluator.write(readiness, {"registry_sha256": checksum(registry)})
    record = json.loads(initiation.read_text())
    record.update(readiness=str(readiness), readiness_sha256=checksum(readiness))
    evaluator.write(initiation, record)
    monkeypatch.setattr(launcher, "preflight", lambda path: json.loads(path.read_text()))
    access_guard("validation", registry, initiation, None)
    readiness.write_text("changed")
    with pytest.raises(ValueError, match="readiness changed"):
        access_guard("validation", registry, initiation, None)
    evaluator.write(readiness, {"registry_sha256": checksum(registry)})
    with pytest.raises(ValueError, match="Test remains sealed"):
        access_guard(
            "test",
            registry,
            initiation,
            tmp_path / "completed-validation",
            tmp_path / "passed-independent-audit",
        )
    for scope in (["validation", "test"], ["test"], []):
        record = json.loads(initiation.read_text())
        record["reservations"] = scope
        evaluator.write(initiation, record)
        with pytest.raises(ValueError, match="exact protocol"):
            access_guard("validation", registry, initiation, None)
        with pytest.raises(ValueError, match="Test remains sealed"):
            access_guard("test", registry, initiation, None)


def test_validation_requires_matching_scope_and_registry(tmp_path: Path) -> None:
    registry = tmp_path / "registry.json"
    evaluator.write(registry, {"execution_scope": ["validation", "test"]})
    initiation = tmp_path / "initiation.json"
    record = {
        "registry_sha256": checksum(registry),
        "reservations": ["validation"],
        "user_instruction": "Validation only",
    }
    evaluator.write(initiation, record)
    with pytest.raises(ValueError, match="exact protocol"):
        access_guard("validation", registry, initiation, None)
    evaluator.write(registry, {"execution_scope": ["validation"]})
    with pytest.raises(ValueError, match="exact protocol"):
        access_guard("validation", registry, initiation, None)
    record["registry_sha256"] = checksum(registry)
    record["user_instruction"] = " "
    evaluator.write(initiation, record)
    with pytest.raises(ValueError, match="exact protocol"):
        access_guard("validation", registry, initiation, None)


def test_cohort_selection_is_outcome_blind_and_damage_is_single_draw() -> None:
    source = [SelectedOriginal(f"s{i}", "A" * 50, "." * 50, f"c{i}") for i in range(12)]
    a = select_cohort(source, "test", 7)
    assert a == select_cohort(list(reversed(source)), "test", 7)
    damaged = damage(a[0])
    assert damaged == damage(a[0])
    assert (
        len(damaged.frozen)
        == sum(a != b for a, b in zip(a[0].sequence, damaged.damaged, strict=True))
        == 3
    )
    with pytest.raises(ValueError, match="shortfall"):
        select_cohort(source, "test", 13)


def test_checkpoint_only_shards_resume_and_reject_future_history(
    tmp_path: Path,
    rehearsal_inputs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, registry = rehearsal_inputs
    master = evaluator.prepare(
        tmp_path / "runs",
        registry=registry,
        manifest=manifest,
        count=2,
        methods=("energy", "feedback_static", "feedback"),
        shard_size=1,
    )
    hashes = {str(p): checksum(p) for p in (master / "checkpoints").iterdir()}

    def no_fit(*args: object, **kwargs: object) -> None:
        pytest.fail("Frozen evaluator attempted fitting")

    monkeypatch.setattr(HistGradientBoostingClassifier, "fit", no_fit)
    actual = evaluator.evaluate_shard
    call_count = 0

    def interrupt_second(*args: Any, **kwargs: Any) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("injected interruption")
        actual(*args, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_shard", interrupt_second)
    with pytest.raises(RuntimeError, match="injected interruption"):
        evaluator.execute(master)
    assert json.loads((master / "status.json").read_text())["status"] == "failed"
    first = [
        p
        for p in (master / "shards").iterdir()
        if json.loads((p / "status.json").read_text())["status"] == "completed"
    ][0]
    first_manifest = checksum(first / "artifacts.sha256.json")
    monkeypatch.setattr(evaluator, "evaluate_shard", actual)
    evaluator.execute(master)
    assert checksum(first / "artifacts.sha256.json") == first_manifest
    assert len(list((master / "shards").iterdir())) == 3
    assert all(checksum(Path(p)) == expected for p, expected in hashes.items())
    checked = audit_master(master)
    assert checked["passed"] and checked["records"] == 54
    originals_trace = (master / "original-folds.jsonl").read_text().splitlines()
    assert len(originals_trace) == 2
    summary = json.loads((master / "summary.json").read_text())
    assert summary["confirmatory"] is False and summary["disruptive_parents"] == 1
    with pytest.raises(ValueError, match="immutable"):
        evaluator.execute(master)
    # Rehashing a modified trace cannot make future feedback causally valid.
    selected = json.loads((master / "completed-shards.json").read_text())
    changed = False
    for name in selected:
        shard = master / name
        for path in shard.glob("scores-*-feedback.jsonl.gz"):
            with gzip.open(path, "rt") as stream:
                frames = [json.loads(s) for s in stream]
            if not frames:
                continue
            frames[0]["history_fold_index"] = 999
            with gzip.open(path, "wt") as stream:
                for frame in frames:
                    stream.write(json.dumps(frame) + "\n")
            evaluator.write(shard / "artifacts.sha256.json", evaluator.artifact_manifest(shard))
            changed = True
            break
        if changed:
            break
    assert changed
    evaluator.write(master / "artifacts.sha256.json", evaluator.artifact_manifest(master))
    with pytest.raises(ValueError, match="past charged failure"):
        audit_master(master)


def test_prepared_checkpoint_tampering_is_rejected_before_queries(
    tmp_path: Path,
    rehearsal_inputs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, registry = rehearsal_inputs
    master = evaluator.prepare(
        tmp_path / "runs",
        registry=registry,
        manifest=manifest,
        count=1,
        methods=("energy", "feedback_static", "feedback"),
    )
    checkpoint = next((master / "checkpoints").iterdir())
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        evaluator.execute(master)
    assert not (master / "attempts.jsonl").exists()


def test_aggregate_rejects_incomplete_cohort(
    tmp_path: Path,
    rehearsal_inputs: tuple[Path, Path],
) -> None:
    manifest, registry = rehearsal_inputs
    master = evaluator.prepare(
        tmp_path / "runs", registry=registry, manifest=manifest, count=1, methods=("energy",)
    )
    with pytest.raises(ValueError, match="complete assigned cohort"):
        summarize(master, [])


def test_initiation_does_not_open_or_bypass_sealed_sources(
    tmp_path: Path,
    rehearsal_inputs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, _ = rehearsal_inputs
    folder = tmp_path / "data/splits-v1/validation"
    folder.mkdir(parents=True)
    spec = json.loads(manifest.read_text())
    spec.update(reservation="validation", sealed=True)
    for name in ("source_pool", "component_map", "frozen_problem"):
        spec[name]["path"] = str(tmp_path / spec[name]["path"])
    reserved_manifest = folder / "manifest.json"
    reserved_manifest.write_text(json.dumps(spec))
    registry = tmp_path / "gate-registry.json"
    registry.write_text(
        json.dumps(
            {
                "execution_scope": ["validation"],
                "reserved_metadata": {
                    "validation": {"manifest_sha256": checksum(reserved_manifest)}
                },
            }
        )
    )
    initiation = tmp_path / "initiation.json"
    initiation.write_text(
        json.dumps(
            {
                "registry_sha256": checksum(registry),
                "reservations": ["validation"],
                "user_instruction": "Begin formal evaluation",
            }
        )
    )
    readiness = tmp_path / "readiness.json"
    evaluator.write(readiness, {"registry_sha256": checksum(registry)})
    record = json.loads(initiation.read_text())
    record.update(readiness=str(readiness), readiness_sha256=checksum(readiness))
    evaluator.write(initiation, record)
    monkeypatch.setattr(launcher, "preflight", lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(evaluation_data, "ROOT", tmp_path)
    source = tmp_path / "source.csv"
    source.chmod(0)
    try:
        with pytest.raises(ValueError, match="still sealed"):
            originals(reserved_manifest, "validation", registry, initiation)
        assert source.stat().st_mode & 0o777 == 0
    finally:
        source.chmod(0o600)


def test_bootstrap_averages_proposal_seeds_within_original(tmp_path: Path) -> None:
    instances = [damage(SelectedOriginal(f"s{i}", "A" * 50, "." * 50, f"c{i}")) for i in range(2)]
    evaluator.write(
        tmp_path / "instances.json",
        [{**asdict(i), "frozen": sorted(i.frozen)} for i in instances],
    )
    evaluator.write(
        tmp_path / "config.json",
        {
            "methods": ["energy", "feedback_static", "feedback"],
            "budgets": [32, 128, 512],
            "proposal_seeds": [20261013, 20261014, 20261015],
            "reservation": "train",
        },
    )
    rows = []
    for index, i in enumerate(instances):
        for seed in (20261013, 20261014, 20261015):
            for method in ("energy", "feedback_static", "feedback"):
                for budget in (32, 128, 512):
                    success = method == "feedback" and (index == 1 or seed == 20261013)
                    rows.append(
                        {
                            "instance_id": i.id,
                            "method": method,
                            "budget": budget,
                            "seed": seed,
                            "disruptive": True,
                            "success": success,
                            "repair": [[4, "C"]] if success else None,
                            "folds": 2 if success else budget,
                            "energy_evaluations": 0,
                            "stop_reason": "witness" if success else "fold_budget",
                            **{
                                name: 2.0 if method == "feedback" else 1.0
                                for name in (
                                    "wall_with_pool_and_verification",
                                    "feature_seconds",
                                    "inference_seconds",
                                    "score_output_seconds",
                                    "energy_seconds",
                                    "fold_seconds",
                                    "verification_seconds",
                                )
                            },
                        }
                    )
    result = summarize(tmp_path, rows)
    comparisons = result["comparisons"]
    assert isinstance(comparisons, list)
    row = next(
        r
        for r in comparisons
        if r["method"] == "feedback" and r["reference"] == "energy" and r["budget"] == 32
    )
    assert np.isclose(row["difference"], 2 / 3)
    assert np.allclose(row["adjusted_98_75_interval"], [1 / 3, 1])
    assert row["mean_wall_ratio"] == 2
    assert result["confirmatory"] is False
    assert result["all_four_adjusted_lower_bounds_positive"] is True
    assert result["both_primary_mean_wall_ratios_at_most_1_25"] is False


def test_mixed_archive_rejected_before_source_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(evaluation_data, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Mixed historical"):
        originals(tmp_path / "dataset.json", "train")


@pytest.mark.parametrize("entry", ["execute", "audit", "saved_audit", "shard"])
def test_test_resume_and_audit_reject_before_payload_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    master = tmp_path / "test-master"
    master.mkdir()
    evaluator.write(master / "config.json", {"reservation": "test"})

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Test payload accessed before scope rejection")

    monkeypatch.setattr(evaluator, "checksum", forbidden)
    monkeypatch.setattr(results_module, "verify_artifacts", forbidden)
    with pytest.raises(ValueError, match="Test remains sealed"):
        if entry == "execute":
            evaluator.execute(master)
        elif entry == "shard":
            evaluator.evaluate_shard(master, tmp_path / "shard", [], 0, {})
        elif entry == "audit":
            results_module.audit_master(master)
        else:
            results_module.saved_audit(master, tmp_path / "audits")
