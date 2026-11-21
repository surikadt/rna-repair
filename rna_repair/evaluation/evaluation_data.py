import csv
import hashlib
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path

from rna_repair.core.candidate_pools import checksum
from rna_repair.core.dataset import DEFAULT_MANIFEST
from rna_repair.core.problem import BASES, Instance, mutate, pairs

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SelectedOriginal:
    sequence_id: str
    sequence: str
    target: str
    component: str


def access_guard(
    reservation: str,
    registry: Path,
    initiation: Path | None,
    validation: Path | None,
    validation_audit: Path | None = None,
) -> None:
    if reservation == "train":
        return
    if reservation not in ("validation", "test"):
        raise ValueError("Quarantine and unknown reservations are excluded")
    if initiation is None:
        raise ValueError("Reserved evaluation requires explicit recorded user initiation")
    record = json.loads(initiation.read_text())
    if (
        record.get("registry_sha256") != checksum(registry)
        or record.get("reservations") != ["validation", "test"]
        or not isinstance(record.get("user_instruction"), str)
        or not record["user_instruction"].strip()
    ):
        raise ValueError("Initiation must record the user's scope and exact protocol registry")
    if reservation == "test":
        if validation is None:
            raise ValueError("Test requires a completed independently audited validation run")
        config = json.loads((validation / "config.json").read_text())
        status = json.loads((validation / "status.json").read_text())
        if (
            config["reservation"] != "validation"
            or config["registry_sha256"] != checksum(registry)
            or config["initiation_sha256"] != checksum(initiation)
            or status["status"] != "completed"
        ):
            raise ValueError("Validation identity or completion does not match")
        from rna_repair.evaluation.evaluation_results import verify_artifacts

        verify_artifacts(validation)
        audit = json.loads((validation / "audit.json").read_text())
        if audit.get("passed") is not True or audit.get("records") != config["expected_records"]:
            raise ValueError("Validation integrity audit has not passed")
        if validation_audit is None:
            raise ValueError("Test requires the independent saved validation audit")
        verify_artifacts(validation_audit)
        audit_config = json.loads((validation_audit / "config.json").read_text())
        checked = json.loads((validation_audit / "checks.json").read_text())
        if (
            Path(audit_config["source"]).resolve() != validation.resolve()
            or audit_config["source_manifest_sha256"]
            != checksum(validation / "artifacts.sha256.json")
            or checked.get("passed") is not True
            or checked.get("records") != config["expected_records"]
        ):
            raise ValueError("Independent validation audit identity or completion differs")


def originals(
    manifest: Path,
    reservation: str,
    registry: Path | None = None,
    initiation: Path | None = None,
    validation: Path | None = None,
    validation_audit: Path | None = None,
) -> list[SelectedOriginal]:
    if manifest.resolve() == ROOT / "dataset.json":
        raise ValueError("Mixed historical archive is not an evaluation input")
    if reservation != "train":
        if registry is None:
            raise ValueError("Reserved sources require explicit recorded user initiation")
        access_guard(reservation, registry, initiation, validation, validation_audit)
    spec = json.loads(manifest.read_text())
    if reservation != "train":
        assert registry is not None
        registered = json.loads(registry.read_text())["reserved_metadata"][reservation]
        if checksum(manifest) != registered["manifest_sha256"]:
            raise ValueError("Reserved manifest differs from initiated protocol")
    if spec.get("reservation", "train") != reservation:
        raise ValueError("Source reservation mismatch")
    if reservation == "train" and spec.get("sealed", False):
        raise ValueError("Train rehearsal refuses sealed sources")
    if reservation not in ("train", "validation", "test"):
        raise ValueError("Excluded reservation")
    if reservation != "train" and manifest.resolve() != (
        ROOT / "data/splits-v1" / reservation / "manifest.json"
    ):
        raise ValueError("Reserved inputs must use canonical separated sources")
    content = {}
    for name in ("source_pool", "component_map", "frozen_problem"):
        path = (manifest.parent / spec[name]["path"]).resolve()
        if path.is_relative_to(ROOT.parent / "initial-research"):
            raise ValueError("Historical mixed sources are excluded")
        if name != "frozen_problem" and path.stat().st_mode & 0o444 == 0:
            raise ValueError("Source is still sealed; this evaluator never changes permissions")
        if checksum(path) != spec[name]["sha256"]:
            raise ValueError(f"Changed pinned source: {name}")
        content[name] = path.read_text()
    frozen = json.loads(content["frozen_problem"])
    if any(
        frozen[k] != expected
        for k, expected in {
            "seed": 20261013,
            "length": [50, 150],
            "frozen_mutations": 3,
            "protocol": "joint-uniform A",
            "maximum_repairs": 3,
            "per_original_damage_draws": 1,
        }.items()
    ):
        raise ValueError("Source differs from the frozen repair problem")
    mapping: dict[str, tuple[str, str]] = {}
    for r in csv.DictReader(io.StringIO(content["component_map"])):
        if r["source_component"] in mapping or r["split"] != reservation:
            raise ValueError("Duplicated component or component outside reservation")
        mapping[r["source_component"]] = r["full_component"], r["split"]
    forbidden_components: set[str] = set()
    forbidden_sequences: set[str] = set()
    if reservation != "train":
        for earlier in ("train",) if reservation == "validation" else ("train", "validation"):
            folder = ROOT / "data/splits-v1" / earlier
            earlier_spec = json.loads((folder / "manifest.json").read_text())
            for name in ("source_pool", "component_map"):
                path = folder / earlier_spec[name]["path"]
                if checksum(path) != earlier_spec[name]["sha256"]:
                    raise ValueError("Changed earlier reservation input")
                rows = list(csv.DictReader(io.StringIO(path.read_text())))
                if name == "source_pool":
                    forbidden_sequences.update(r["sequence"] for r in rows)
                else:
                    forbidden_components.update(r["full_component"] for r in rows)
    selected = []
    ids: set[str] = set()
    for row in csv.DictReader(io.StringIO(content["source_pool"])):
        component, _ = mapping[row["source_component"]]
        sequence, target = row["sequence"], row["target_structure"]
        if (
            row["sequence_id"] in ids
            or not 50 <= len(sequence) <= 150
            or set(sequence) - set(BASES)
            or len(target) != len(sequence)
            or component in forbidden_components
            or sequence in forbidden_sequences
        ):
            raise ValueError("Invalid original, duplicate ID or crossed reservation")
        pairs(target)
        ids.add(row["sequence_id"])
        selected.append(SelectedOriginal(row["sequence_id"], sequence, target, component))
    return selected


def select_cohort(
    source: list[SelectedOriginal], reservation: str, count: int
) -> list[SelectedOriginal]:
    if count < 1 or count > len(source):
        raise ValueError("Invalid cohort size; never silently report a shortfall")
    return sorted(
        source,
        key=lambda r: (
            hashlib.sha256(
                f"formal-ranking-v1:20261110:{reservation}:{r.sequence_id}".encode()
            ).hexdigest(),
            r.sequence_id,
        ),
    )[:count]


def damage(original: SelectedOriginal) -> Instance:
    rng = random.Random(f"20261013:A:m3:{original.sequence_id}")
    edits = tuple(
        sorted(
            (p, rng.choice([b for b in BASES if b != original.sequence[p]]))
            for p in rng.sample(range(len(original.sequence)), 3)
        )
    )
    return Instance(
        f"A:m3:{original.sequence_id}",
        original.sequence_id,
        original.component,
        mutate(original.sequence, edits),
        original.target,
        frozenset(p for p, _ in edits),
    )


def default_manifest(reservation: str) -> Path:
    return (
        DEFAULT_MANIFEST
        if reservation == "train"
        else (ROOT / "data/splits-v1" / reservation / "manifest.json")
    )
