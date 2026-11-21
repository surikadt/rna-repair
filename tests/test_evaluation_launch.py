from pathlib import Path

import pytest

import rna_repair.evaluation.evaluation_launch as evaluation_launch
from rna_repair.core.candidate_pools import checksum
from rna_repair.evaluation.frozen_evaluation import artifact_manifest, write


def test_launch_pins_audited_source_and_validation_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = tmp_path / "evaluator.py"
    module.write_text("frozen evaluator\n")
    registry = tmp_path / "registry.json"
    registry.write_text("{}")
    ready = tmp_path / "ready"
    ready.mkdir()
    evidence = []
    for label in ("rehearsal", "audit"):
        directory = tmp_path / label
        directory.mkdir()
        write(directory / "checks.json", {"passed": True})
        write(directory / "artifacts.sha256.json", artifact_manifest(directory))
        write(directory / "status.json", {"status": "completed"})
        evidence.append(directory)
    record = {
        "source_sha256": {"evaluator.py": checksum(module)},
        "packages": {},
        "registry": str(registry),
        "registry_sha256": checksum(registry),
        **{label: str(path) for label, path in zip(("rehearsal", "audit"), evidence, strict=True)},
        **{
            f"{label}_manifest_sha256": checksum(path / "artifacts.sha256.json")
            for label, path in zip(("rehearsal", "audit"), evidence, strict=True)
        },
    }
    readiness = ready / "readiness.json"
    write(readiness, record)
    write(ready / "artifacts.sha256.json", artifact_manifest(ready))
    write(ready / "status.json", {"status": "completed"})
    monkeypatch.setattr(evaluation_launch, "ROOT", tmp_path)
    assert evaluation_launch.preflight(readiness) == record
    validation = tmp_path / "validation"
    validation.mkdir()
    config = {"registry_sha256": checksum(registry), "code_sha256": record["source_sha256"]}
    write(validation / "config.json", config)
    assert evaluation_launch.preflight(readiness, validation) == record
    config["code_sha256"] = {"evaluator.py": "changed"}
    write(validation / "config.json", config)
    with pytest.raises(ValueError, match="same evaluated source"):
        evaluation_launch.preflight(readiness, validation)
    module.write_text("changed evaluator\n")
    with pytest.raises(ValueError, match="audited readiness"):
        evaluation_launch.preflight(readiness)


def test_launch_rejects_environment_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ready = tmp_path / "ready"
    ready.mkdir()
    write(ready / "readiness.json", {"source_sha256": {}, "packages": {"torch": "frozen"}})
    write(ready / "artifacts.sha256.json", artifact_manifest(ready))
    write(ready / "status.json", {"status": "completed"})
    monkeypatch.setattr(evaluation_launch, "version", lambda _: "changed")
    with pytest.raises(ValueError, match="Environment differs"):
        evaluation_launch.preflight(ready / "readiness.json")
