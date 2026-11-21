import csv
import hashlib
import json
from pathlib import Path

import pytest

from rna_repair.core.dataset import load_dataset


def test_prepared_input_is_validated_and_search_inputs_stay_public(
    prepared_dataset: tuple[Path, Path],
) -> None:
    source, manifest = prepared_dataset
    data = load_dataset(source, 1, manifest)
    assert data.validation.checked_instances == 1
    assert len(data.validation.original_target_folds) == 1
    assert data.instances[0].component == "component1"
    assert not hasattr(data.instances[0], "original")
    assert data.validation.input_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("damaged_sequence", "A" * 50, "damaged sequence"),
        (
            "target_structure",
            "(((............................................)))",
            "target differs",
        ),
        ("family_group", "false-component", "component does not match"),
        ("sequence", "A" * 7, "original sequence/target"),
        ("frozen_positions", "[1, 1, 1]", "frozen positions differ"),
        ("frozen_positions", "[1.0, 2, 3]", "integer frozen positions"),
        ("damage_edits", "[]", "damage edits differ"),
        ("provisional_split", "test", "final train reservation"),
    ],
)
def test_inconsistent_input_rows_are_rejected(
    prepared_dataset: tuple[Path, Path], field: str, value: str, message: str
) -> None:
    source, manifest = prepared_dataset
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0][field] = value
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=message):
        load_dataset(source, 1, manifest)


def test_changed_source_files_do_not_match_the_pinned_manifest(
    prepared_dataset: tuple[Path, Path],
) -> None:
    source, manifest = prepared_dataset
    (manifest.parent / "source_pool.csv").write_text("changed source")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dataset(source, 1, manifest)


def test_false_train_claim_cannot_override_final_reservation(
    prepared_dataset: tuple[Path, Path],
) -> None:
    source, manifest = prepared_dataset
    mapping = manifest.parent / "component_map.csv"
    mapping.write_text(mapping.read_text().replace("train", "test"))
    spec = json.loads(manifest.read_text())
    spec["component_map"]["sha256"] = hashlib.sha256(mapping.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="final train reservation"):
        load_dataset(source, 1, manifest)


def test_a_pinned_but_incorrect_target_is_caught_by_fresh_folding(
    prepared_dataset: tuple[Path, Path],
) -> None:
    source, manifest = prepared_dataset
    wrong_target = "(((............................................)))"
    for filename in ("source_pool.csv", "input.csv"):
        p = manifest.parent / filename
        p.write_text(p.read_text().replace("." * 50, wrong_target))
    spec = json.loads(manifest.read_text())
    spec["source_pool"]["sha256"] = hashlib.sha256(
        (manifest.parent / "source_pool.csv").read_bytes()
    ).hexdigest()
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="original MFE"):
        load_dataset(source, 1, manifest)
