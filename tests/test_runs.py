import hashlib
import json
import os
from pathlib import Path

import pytest

from benchmark import Config, main


def test_run_saves_reproducible_artifacts_and_a_fresh_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared_dataset: tuple[Path, Path]
) -> None:
    def processor() -> str:
        print("python stdout captured")
        os.write(2, b"native stderr captured\n")
        return "test CPU"

    monkeypatch.setattr("benchmark.platform.processor", processor)
    source, manifest = prepared_dataset
    config = Config(
        source, tmp_path / "runs", 1, ("random",), (2,), 3, 10, 17, dataset_manifest=manifest
    )
    run = main(config)
    assert json.loads((run / "status.json").read_text())["status"] == "completed"
    assert (run / "input.csv").read_bytes() == source.read_bytes()
    log = (run / "console.log").read_text()
    assert "python stdout captured" in log
    assert "native stderr captured" in log
    events = [json.loads(line) for line in (run / "folds.jsonl").read_text().splitlines()]
    assert [e["phase"] for e in events] == ["search", "verification"]
    assert all(not e["cached"] for e in events)
    for name, checksum in json.loads((run / "artifacts.sha256.json").read_text()).items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == checksum
    assert main(config) != run


def test_failed_run_retains_traceback_and_status(
    tmp_path: Path, prepared_dataset: tuple[Path, Path]
) -> None:
    config = Config(
        tmp_path / "missing.csv",
        tmp_path / "runs",
        1,
        ("local",),
        (2,),
        3,
        10,
        17,
        dataset_manifest=prepared_dataset[1],
    )
    with pytest.raises(FileNotFoundError):
        main(config)
    run = next(config.output.iterdir())
    assert json.loads((run / "status.json").read_text())["status"] == "failed"
    assert "Traceback" in (run / "console.log").read_text()
    assert (run / "config.json").exists()


def test_failed_verification_does_not_publish_a_success(
    tmp_path: Path, prepared_dataset: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from folding import Fold
    from heuristics import Oracle

    original_get = Oracle.get

    def get(self: Oracle, sequence: str, phase: str = "search") -> Fold:
        if phase == "verification":
            return Fold("(" * 3 + "." * (len(sequence) - 6) + ")" * 3, 0.0)
        return original_get(self, sequence, phase)

    monkeypatch.setattr(Oracle, "get", get)
    source, manifest = prepared_dataset
    config = Config(
        source, tmp_path / "runs", 1, ("random",), (2,), 1, 1, 17, dataset_manifest=manifest
    )
    with pytest.raises(RuntimeError, match="verification failed"):
        main(config)
    run = next(config.output.iterdir())
    assert (run / "results.jsonl").read_text() == ""
    assert json.loads((run / "status.json").read_text())["status"] == "failed"


def test_offline_pool_audit_records_cache_provenance_and_candidate_ranks(
    tmp_path: Path,
    prepared_dataset: tuple[Path, Path],
) -> None:
    from audit_pools import main as audit

    source, manifest = prepared_dataset
    run = main(
        Config(source, tmp_path / "runs", 1, ("random",), (2,), 1, 1, 17, dataset_manifest=manifest)
    )
    reviewed = audit(run, 1, manifest, tmp_path / "audits")
    assert json.loads((reviewed / "status.json").read_text())["status"] == "completed"
    result = json.loads((reviewed / "results.jsonl").read_text())
    assert result["already_target"]
    assert result["pool_contains_repair"]
    assert result["shells"][0]["pool_count"] == 1
    assert "energy" in result["shells"][0]["first_restoring_rank"]
    assert result["reused_mfe_predictions"] >= 1
