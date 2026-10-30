import csv
import hashlib
import json
import os
from pathlib import Path

import pytest

from benchmark import Config, main


def test_run_saves_reproducible_artifacts_and_a_fresh_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def processor() -> str:
        print("python stdout captured")
        os.write(2, b"native stderr captured\n")
        return "test CPU"

    monkeypatch.setattr("benchmark.platform.processor", processor)
    source = tmp_path / "input.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "protocol",
                "m",
                "provisional_split",
                "instance_id",
                "sequence_id",
                "family_group",
                "damaged_sequence",
                "target_structure",
                "frozen_positions",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "protocol": "A",
                "m": 3,
                "provisional_split": "train",
                "instance_id": "same",
                "sequence_id": "same",
                "family_group": "test",
                "damaged_sequence": "AAAAAAA",
                "target_structure": ".......",
                "frozen_positions": "[1, 2, 3]",
            }
        )
    config = Config(source, tmp_path / "runs", 1, ("random",), (2,), 3, 10, 17)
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


def test_failed_run_retains_traceback_and_status(tmp_path: Path) -> None:
    config = Config(tmp_path / "missing.csv", tmp_path / "runs", 1, ("local",), (2,), 3, 10, 17)
    with pytest.raises(FileNotFoundError):
        main(config)
    run = next(config.output.iterdir())
    assert json.loads((run / "status.json").read_text())["status"] == "failed"
    assert "Traceback" in (run / "console.log").read_text()
    assert (run / "config.json").exists()
