import csv
import hashlib
import json
import stat
from pathlib import Path

import pytest

from rna_repair.core.dataset import load_dataset
from rna_repair.core.partitions import build, internal_split
from rna_repair.studies.proposal_study import prepare


def test_sources_are_physically_separated_and_reserved_manifests_rejected(
    tmp_path: Path, prepared_dataset: tuple[Path, Path]
) -> None:
    source, manifest = prepared_dataset
    spec = json.loads(manifest.read_text())
    pool = manifest.parent / "source_pool.csv"
    mapping = manifest.parent / "component_map.csv"
    with pool.open() as stream:
        rows = list(csv.DictReader(stream))
    with mapping.open() as stream:
        components = list(csv.DictReader(stream))
    for index, split in enumerate(("validation", "test", "quarantine"), 1):
        rows.append(
            {
                **rows[0],
                "sequence_id": f"reserved{index}",
                "sequence": "ACGU"[index] * 50,
                "source_component": f"family{index + 1}",
            }
        )
        components.append(
            {
                "source_component": f"family{index + 1}",
                "full_component": f"component{index + 1}",
                "split": split,
            }
        )
    for name, path, entries in (
        ("source_pool", pool, rows),
        ("component_map", mapping, components),
    ):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
        spec[name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(spec))
    output = tmp_path / "partitions"
    build(output, manifest)
    catalog = json.loads((output / "catalog.json").read_text())
    assert all(r["originals"] == 1 for r in catalog["reservations"].values())
    assert (
        load_dataset(source, 1, output / "train/manifest.json").instances[0].sequence_id
        == "source1"
    )
    for split in ("validation", "test", "quarantine"):
        for filename in ("source.csv", "components.csv"):
            assert stat.S_IMODE((output / split / filename).stat().st_mode) == 0
        with pytest.raises(ValueError, match="refuses reserved or sealed"):
            load_dataset(source, 1, output / split / "manifest.json")
        exclusions = tmp_path / "empty.csv"
        exclusions.write_text("sequence_id\n")
        with pytest.raises(ValueError, match="refuses reserved or sealed"):
            prepare(tmp_path / "studies", 1, output / split / "manifest.json", exclusions, 1)
    assert internal_split("component1") in ("fit", "dev")
    with pytest.raises(FileExistsError):
        build(output, manifest)


def test_related_component_cannot_cross_official_reservations(
    tmp_path: Path, prepared_dataset: tuple[Path, Path]
) -> None:
    _, manifest = prepared_dataset
    pool = manifest.parent / "source_pool.csv"
    mapping = manifest.parent / "component_map.csv"
    with pool.open() as stream:
        rows = list(csv.DictReader(stream))
    rows.append(
        {**rows[0], "sequence_id": "other", "source_component": "family2", "sequence": "C" * 50}
    )
    with pool.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mapping.write_text(
        "source_component,full_component,split\nfamily1,component1,train\nfamily2,component1,test\n"
    )
    spec = json.loads(manifest.read_text())
    for key, path in (("source_pool", pool), ("component_map", mapping)):
        spec[key]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="component crosses"):
        build(tmp_path / "partitions", manifest)
