import csv
import json
from pathlib import Path

import pytest

from rna_repair.studies.proposal_results import component_bootstrap, summarize
from rna_repair.studies.proposal_study import execute, prepare


def test_component_bootstrap_preserves_original_weighting_inside_resampled_blocks() -> None:
    values = {"a1": 1.0, "a2": 1.0, "a3": 1.0, "b": -1.0}
    components = {"a1": "A", "a2": "A", "a3": "A", "b": "B"}
    samples = component_bootstrap(values, components, 2000, 17)
    assert set(samples) == {-1.0, 0.5, 1.0}
    assert samples == component_bootstrap(values, components, 2000, 17)


def test_prepared_study_rejects_modified_cohort_before_starting_children(
    tmp_path: Path,
    prepared_dataset: tuple[Path, Path],
) -> None:
    _, manifest = prepared_dataset
    excluded = tmp_path / "excluded.csv"
    excluded.write_text("sequence_id\n")
    run = prepare(tmp_path / "studies", 1, manifest, excluded, 1)
    (run / "input.csv").write_text("changed input")
    with pytest.raises(ValueError, match="Frozen cohort changed"):
        execute(run)
    assert json.loads((run / "status.json").read_text())["status"] == "failed"
    assert not (run / "children").exists()


def test_small_study_preserves_inputs_completes_all_seeds_and_audits_outputs(
    tmp_path: Path,
    prepared_dataset: tuple[Path, Path],
) -> None:
    _, manifest = prepared_dataset
    excluded = tmp_path / "excluded.csv"
    excluded.write_text("sequence_id\n")
    run = prepare(tmp_path / "studies", 1, manifest, excluded, 2)
    frozen = (run / "plan.json").read_bytes()
    with (run / "input.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert "damaged_structure" not in rows[0]
    execute(run)
    assert (run / "plan.json").read_bytes() == frozen
    assert json.loads((run / "status.json").read_text())["status"] == "completed"
    assert len((run / "child-results.jsonl").read_text().splitlines()) == 6
    output = summarize(run)
    result = json.loads((output / "analysis.json").read_text())
    assert result["records"] == 12
    assert result["originals"] == result["components"] == 1
    assert result["all_artifacts_and_counters_verified"]
    assert all(m["difference"] == 0 for m in result["metrics"])
    assert all(m["component_bootstrap_ci"] == [0, 0] for m in result["metrics"])
    with pytest.raises(ValueError, match="Only a prepared study"):
        execute(run)


@pytest.mark.parametrize("disruptive", [False, True])
def test_heuristic_study_freezes_all_methods_and_audits_compressed_traces(
    tmp_path: Path,
    prepared_dataset: tuple[Path, Path],
    disruptive: bool,
) -> None:
    import hashlib

    from rna_repair.core.folding import fold
    from rna_repair.core.heuristics import METHODS
    from rna_repair.studies.heuristic_results import summarize as summarize_heuristics

    _, manifest = prepared_dataset
    if disruptive:
        pool = manifest.parent / "source_pool.csv"
        with pool.open() as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["sequence"] = "GUUCUGGAACGCGCUUCUAUUAGGUAGUGCAUCUAUUUACAUCUCUUAGU"
        rows[0]["target_structure"] = fold(rows[0]["sequence"]).structure
        with pool.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        spec = json.loads(manifest.read_text())
        spec["source_pool"]["sha256"] = hashlib.sha256(pool.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(spec))
    excluded = tmp_path / "excluded.csv"
    excluded.write_text("sequence_id\n")
    run = prepare(tmp_path / "studies", 1, manifest, excluded, 2, study="heuristic")
    plan = json.loads((run / "plan.json").read_text())
    assert plan["methods"] == list(METHODS)
    assert len(plan["jobs"]) == 21
    assert plan["budgets"] == [32, 128, 512]
    execute(run)
    if not disruptive:
        frozen_log = b"Completed jobs\n"
        (run / "launcher.log").write_bytes(frozen_log + b"Analysis starting\n")
        manifest_path = run / "artifacts.sha256.json"
        artifacts = json.loads(manifest_path.read_text())
        artifacts["launcher.log"] = hashlib.sha256(frozen_log).hexdigest()
        manifest_path.write_text(json.dumps(artifacts))
    output = summarize_heuristics(run)
    result = json.loads((output / "analysis.json").read_text())
    assert result["records"] == 63
    assert result["originals"] == result["components"] == 1
    assert result["all_artifacts_and_counters_verified"]
    assert result["disruptive"] == int(disruptive)
    assert all(0 <= m["success_rate"] <= 1 for m in result["metrics"])
    if disruptive:
        assert len(result["paired_differences"]) == 63
        for metric in result["metrics"]:
            if metric["population"] == "disruptive":
                assert metric["component_bootstrap_ci"] == [metric["success_rate"]] * 2
    else:
        assert all(m["success_rate"] == 1 for m in result["metrics"])
        log_check = result["append_only_launcher_log_validation"][0]
        assert log_check["verified_prefix_bytes"] == len(b"Completed jobs\n")
        assert log_check["appended_bytes"] == len(b"Analysis starting\n")
        (run / "launcher.log").write_bytes(b"Changed jobs\nAnalysis starting\n")
        with pytest.raises(ValueError, match="recorded prefix changed"):
            summarize_heuristics(run)
        (run / "launcher.log").write_bytes(frozen_log + b"Analysis starting\n")
    child = Path(json.loads((run / "child-results.jsonl").read_text().splitlines()[0])["path"])
    assert (child / "folds.jsonl.gz").exists()
    assert not (child / "folds.jsonl").exists()
    with (child / "folds.jsonl.gz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(AssertionError):
        summarize_heuristics(run)


def test_extra_exclusions_are_applied_before_cohort_selection(
    tmp_path: Path,
    prepared_dataset: tuple[Path, Path],
) -> None:
    _, manifest = prepared_dataset
    excluded = tmp_path / "excluded.csv"
    excluded.write_text("sequence_id\n")
    extra = tmp_path / "previous-cohort.csv"
    extra.write_text("sequence_id\nsource1\n")
    with pytest.raises(ValueError, match="Not enough eligible"):
        prepare(
            tmp_path / "studies",
            1,
            manifest,
            excluded,
            1,
            study="heuristic",
            extra_exclusions=(extra,),
        )
