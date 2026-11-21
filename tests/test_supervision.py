import csv
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import cast

import pytest

from rna_repair.core.folding import fold
from rna_repair.core.partitions import build, internal_split
from rna_repair.core.supervision import Subset, execute, load_examples, prepare
from rna_repair.studies.proposal_study import execute as execute_study
from rna_repair.studies.proposal_study import prepare as prepare_study


def test_pilot_reuses_actual_folded_labels_and_guards_internal_subsets(
    tmp_path: Path, prepared_dataset: tuple[Path, Path]
) -> None:
    _, manifest = prepared_dataset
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
    partition = tmp_path / "partitions"
    build(partition, manifest)
    train_manifest = partition / "train/manifest.json"
    exclusions = tmp_path / "empty.csv"
    exclusions.write_text("sequence_id\n")
    source = prepare_study(
        tmp_path / "studies", 1, train_manifest, exclusions, 2, study="heuristic"
    )
    execute_study(source)
    pilot = prepare(source, tmp_path / "pilots", 1, train_manifest)
    execute(pilot)
    assert json.loads((pilot / "status.json").read_text())["status"] == "completed"
    summary = json.loads((pilot / "summary.json").read_text())
    subset = cast(Subset, internal_split("component1"))
    other: Subset = "dev" if subset == "fit" else "fit"
    assert summary["subsets"][subset]["originals"] == 1
    assert summary["subsets"][other]["originals"] == 0
    assert summary["unique_candidates"] > 0
    assert summary["fresh_positive_verification_folds"] > 0
    assert summary["label_generation_search_folds"] == 0
    examples = list(load_examples(pilot, subset))
    assert len(examples) == summary["unique_candidates"]
    assert sum(e.restores for e in examples) == summary["fresh_positive_verification_folds"]
    assert len({(e.instance.id, e.edits) for e in examples}) == len(examples)
    assert all(not any(i in e.instance.frozen for i, _ in e.edits) for e in examples)
    with pytest.raises(ValueError, match="Only official-train"):
        list(load_examples(pilot, cast(Subset, "test")))
    with pytest.raises(ValueError, match="Only a prepared"):
        execute(pilot)
    artifacts = json.loads((pilot / "artifacts.sha256.json").read_text())
    for filename in ("instances.json", "candidates.jsonl.gz"):
        target = pilot / other / filename
        shutil.copyfile(pilot / subset / filename, target)
        artifacts[f"{other}/{filename}"] = hashlib.sha256(target.read_bytes()).hexdigest()
    (pilot / "artifacts.sha256.json").write_text(json.dumps(artifacts))
    with pytest.raises(ValueError, match="Related component belongs"):
        list(load_examples(pilot, other))
    candidate_path = pilot / subset / "candidates.jsonl.gz"
    with gzip.open(candidate_path, "rt") as stream:
        entries = [json.loads(line) for line in stream]
    entries[0]["candidate_mfe"] = "forbidden feature"
    with gzip.open(candidate_path, "wt") as stream:
        for entry in entries:
            stream.write(json.dumps(entry) + "\n")
    artifacts[f"{subset}/candidates.jsonl.gz"] = hashlib.sha256(
        candidate_path.read_bytes()
    ).hexdigest()
    (pilot / "artifacts.sha256.json").write_text(json.dumps(artifacts))
    with pytest.raises(ValueError, match="Unexpected candidate training schema"):
        list(load_examples(pilot, subset))
