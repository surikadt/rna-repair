import csv
import hashlib
import json
import random
from pathlib import Path

import pytest

from rna_repair.core.problem import BASES, mutate


@pytest.fixture
def prepared_dataset(tmp_path: Path) -> tuple[Path, Path]:
    sequence = "A" * 50
    rng = random.Random("20261013:A:m3:source1")
    edits = tuple(
        sorted(
            (i, rng.choice([b for b in BASES if b != sequence[i]]))
            for i in rng.sample(range(50), 3)
        )
    )
    files: dict[str, list[dict[str, str]]] = {
        "source_pool": [
            {
                "sequence_id": "source1",
                "sequence": sequence,
                "target_structure": "." * 50,
                "source_component": "family1",
            }
        ],
        "component_map": [
            {
                "source_component": "family1",
                "full_component": "component1",
                "split": "train",
            }
        ],
        "input": [
            {
                "protocol": "A",
                "m": "3",
                "provisional_split": "train",
                "instance_id": "A:m3:source1",
                "sequence_id": "source1",
                "family_group": "component1",
                "sequence": sequence,
                "damaged_sequence": mutate(sequence, edits),
                "target_structure": "." * 50,
                "frozen_positions": json.dumps([i + 1 for i, b in edits]),
                "damage_edits": json.dumps([[i + 1, b] for i, b in edits]),
            }
        ],
    }
    for name, rows in files.items():
        with (tmp_path / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    frozen = {
        "version": "synthetic-test-v1",
        "seed": 20261013,
        "length": [50, 150],
        "frozen_mutations": 3,
        "protocol": "joint-uniform A",
        "maximum_repairs": 3,
        "per_original_damage_draws": 1,
    }
    (tmp_path / "frozen.json").write_text(json.dumps(frozen))
    manifest: dict[str, int | dict[str, str]] = {"schema_version": 1}
    for name, filename in [
        ("source_pool", "source_pool.csv"),
        ("component_map", "component_map.csv"),
        ("frozen_problem", "frozen.json"),
    ]:
        path = tmp_path / filename
        manifest[name] = {"path": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    spec = tmp_path / "manifest.json"
    spec.write_text(json.dumps(manifest))
    return tmp_path / "input.csv", spec
