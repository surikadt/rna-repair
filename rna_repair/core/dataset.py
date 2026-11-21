import csv
import hashlib
import io
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import RNA

from rna_repair.core.folding import fold
from rna_repair.core.problem import BASES, Instance, mutate

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "data/splits-v1/train/manifest.json"


@dataclass(frozen=True)
class Original:
    sequence: str
    target: str
    component: str
    split: str


@dataclass(frozen=True)
class TargetCheck:
    sequence_id: str
    structure: str
    energy: float


@dataclass(frozen=True)
class Validation:
    input_sha256: str
    manifest_sha256: str
    source_sha256: dict[str, str]
    mutation_seed: int
    source_version: str
    viennarna: str
    checked_instances: int
    components: int
    original_target_folds: tuple[TargetCheck, ...]
    wall_seconds: float


@dataclass(frozen=True)
class Dataset:
    instances: tuple[Instance, ...]
    validation: Validation


def load_dataset(path: Path, limit: int, manifest: Path = DEFAULT_MANIFEST) -> Dataset:
    start = time.perf_counter()
    if limit < 1:
        raise ValueError("Instance limit must be positive")
    if RNA.__version__ != "2.7.2":
        raise ValueError("Dataset validation requires ViennaRNA 2.7.2")
    manifest_bytes = manifest.read_bytes()
    spec = json.loads(manifest_bytes)
    if spec.get("reservation", "train") != "train" or spec.get("sealed", False):
        raise ValueError("Training loader refuses reserved or sealed data")
    if manifest.resolve() == Path(__file__).resolve().parents[2] / "dataset.json":
        raise ValueError("Mixed historical archive is not a training input; run partitions.py")
    if spec["schema_version"] != 1:
        raise ValueError("Unsupported dataset manifest schema")
    sources: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    for name in ("source_pool", "component_map", "frozen_problem"):
        source = (manifest.parent / spec[name]["path"]).resolve()
        content = source.read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        if checksum != spec[name]["sha256"]:
            raise ValueError(f"Pinned {name} checksum mismatch: {source}")
        sources[name], hashes[name] = content, checksum
    frozen = json.loads(sources["frozen_problem"])
    if (
        frozen["length"] != [50, 150]
        or frozen["frozen_mutations"] != 3
        or frozen["protocol"] != "joint-uniform A"
        or frozen["maximum_repairs"] != 3
        or frozen["per_original_damage_draws"] != 1
    ):
        raise ValueError("Manifest does not describe the frozen three-mutation benchmark")
    components = {
        row["source_component"]: (row["full_component"], row["split"])
        for row in csv.DictReader(io.StringIO(sources["component_map"].decode()))
    }
    originals: dict[str, Original] = {}
    for row in csv.DictReader(io.StringIO(sources["source_pool"].decode())):
        component, split = components[row["source_component"]]
        if row["sequence_id"] in originals:
            raise ValueError(f"Duplicate source ID: {row['sequence_id']}")
        originals[row["sequence_id"]] = Original(
            row["sequence"], row["target_structure"], component, split
        )
    content = path.read_bytes()
    instances: list[Instance] = []
    seen: set[str] = set()
    checks: list[TargetCheck] = []
    for row in csv.DictReader(io.StringIO(content.decode())):
        if row["protocol"] != "A" or int(row["m"]) != 3:
            continue
        if row["sequence_id"] not in originals:
            raise ValueError(f"Unknown original: {row['sequence_id']}")
        if row["instance_id"] != f"A:m3:{row['sequence_id']}":
            raise ValueError("Instance ID does not match the assigned mutation draw")
        original = originals[row["sequence_id"]]
        if original.split != "train" or row["provisional_split"] != "train":
            raise ValueError(
                f"{row['instance_id']}: original is outside the final train reservation"
            )
        if row["family_group"] != original.component:
            raise ValueError(f"{row['instance_id']}: component does not match the final map")
        if not 50 <= len(original.sequence) <= 150 or set(original.sequence) - set(BASES):
            raise ValueError(
                f"{row['instance_id']}: original is outside the source length/alphabet scope"
            )
        if row["sequence"] != original.sequence or row["target_structure"] != original.target:
            raise ValueError(
                f"{row['instance_id']}: original sequence/target differs from the pinned source"
            )
        positions = json.loads(row["frozen_positions"])
        if (
            not isinstance(positions, list)
            or len(positions) != 3
            or any(type(i) is not int for i in positions)
        ):
            raise ValueError(f"{row['instance_id']}: expected three integer frozen positions")
        rng = random.Random(f"{frozen['seed']}:A:m3:{row['sequence_id']}")
        edits = tuple(
            sorted(
                (i, rng.choice([b for b in BASES if b != original.sequence[i]]))
                for i in rng.sample(range(len(original.sequence)), 3)
            )
        )
        if sorted(positions) != [i + 1 for i, _ in edits]:
            raise ValueError(
                f"{row['instance_id']}: frozen positions differ from the assigned draw"
            )
        if row["damaged_sequence"] != mutate(original.sequence, edits):
            raise ValueError(
                f"{row['instance_id']}: damaged sequence differs from the assigned draw"
            )
        if json.loads(row["damage_edits"]) != [[i + 1, b] for i, b in edits]:
            raise ValueError(f"{row['instance_id']}: damage edits differ from the assigned draw")
        if row["sequence_id"] in seen:
            raise ValueError(f"Repeated original: {row['sequence_id']}")
        prediction = fold(original.sequence)
        if prediction.structure != original.target:
            raise ValueError(f"{row['instance_id']}: target is not the pinned model's original MFE")
        checks.append(TargetCheck(row["sequence_id"], prediction.structure, prediction.energy))
        seen.add(row["sequence_id"])
        instances.append(
            Instance(
                row["instance_id"],
                row["sequence_id"],
                original.component,
                row["damaged_sequence"],
                original.target,
                frozenset(i - 1 for i in positions),
            )
        )
        if len(instances) == limit:
            break
    if not instances:
        raise ValueError("Input contains no eligible joint-uniform three-mutation instances")
    return Dataset(
        tuple(instances),
        Validation(
            hashlib.sha256(content).hexdigest(),
            hashlib.sha256(manifest_bytes).hexdigest(),
            hashes,
            frozen["seed"],
            frozen["version"],
            RNA.__version__,
            len(instances),
            len({i.component for i in instances}),
            tuple(checks),
            time.perf_counter() - start,
        ),
    )
