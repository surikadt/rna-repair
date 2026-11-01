import csv
import json
from pathlib import Path

import pytest

from proposal_results import component_bootstrap, summarize
from proposal_study import execute, prepare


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
