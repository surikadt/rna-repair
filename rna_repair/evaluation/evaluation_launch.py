import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import cast

from rna_repair.core.candidate_pools import checksum
from rna_repair.evaluation.evaluation_results import verify_artifacts
from rna_repair.evaluation.frozen_evaluation import ROOT, prepare
from rna_repair.source import project_source_files


def preflight(readiness: Path, validation: Path | None = None) -> dict[str, object]:
    verify_artifacts(readiness.parent)
    record = json.loads(readiness.read_text())
    if record.get("execution_scope") != ["validation"]:
        raise ValueError("Readiness must authorize validation only; test remains sealed")
    source_names = {str(p.relative_to(ROOT)) for p in project_source_files(ROOT)}
    if set(record["source_sha256"]) != source_names:
        raise ValueError("Readiness must pin the complete current source set")
    if record.get("python") != sys.version:
        raise ValueError("Python differs from audited readiness")
    for name, expected in record["source_sha256"].items():
        if checksum(ROOT / name) != expected:
            raise ValueError(f"Source differs from audited readiness: {name}")
    for name, expected in record["packages"].items():
        if version(name) != expected:
            raise ValueError(f"Environment differs from audited readiness: {name}")
    if set(record["packages"]) != {"numpy", "scikit-learn", "torch", "ViennaRNA"}:
        raise ValueError("Environment readiness must pin all inference packages")
    if checksum(Path(record["registry"])) != record["registry_sha256"]:
        raise ValueError("Protocol registry differs from readiness")
    for field in ("rehearsal", "audit"):
        path = Path(record[field])
        if checksum(path / "artifacts.sha256.json") != record[f"{field}_manifest_sha256"]:
            raise ValueError("Rehearsal/audit identity changed")
        verify_artifacts(path)
    checked = json.loads((Path(record["audit"]) / "checks.json").read_text())
    if checked.get("passed") is not True:
        raise ValueError("Readiness requires a passed saved rehearsal audit")
    rehearsal = Path(record["rehearsal"])
    rehearsal_config = json.loads((rehearsal / "config.json").read_text())
    audit_config = json.loads((Path(record["audit"]) / "config.json").read_text())
    if (
        rehearsal_config["reservation"] != "train"
        or not rehearsal_config["replay"]
        or rehearsal_config["registry_sha256"] != record["registry_sha256"]
        or rehearsal_config["code_sha256"] != record["source_sha256"]
        or Path(audit_config["source"]).resolve() != rehearsal.resolve()
        or audit_config["source_manifest_sha256"] != record["rehearsal_manifest_sha256"]
    ):
        raise ValueError("Readiness audit/rehearsal linkage differs")
    replay = checked.get("replay", {})
    if (
        replay.get("records_identical_except_timing") != 504
        or replay.get("trace_files_checked") != 336
        or replay.get("score_frames_checked") != 1868
        or replay.get("maximum_probability_difference") != 0.0
    ):
        raise ValueError("Complete seven-policy train replay has not passed")
    if validation is not None:
        config = json.loads((validation / "config.json").read_text())
        if config["registry_sha256"] != record["registry_sha256"]:
            raise ValueError("Validation used another protocol registry")
        if config["code_sha256"] != record["source_sha256"]:
            raise ValueError("Test must use the same evaluated source as validation")
    return cast(dict[str, object], record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("check")
    p.add_argument("readiness", type=Path)
    p = commands.add_parser("prepare")
    p.add_argument("reservation", choices=("validation",))
    p.add_argument("--readiness", type=Path, required=True)
    p.add_argument("--initiation", type=Path, required=True)
    p.add_argument("--validation", type=Path)
    p.add_argument("--validation-audit", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    validation = args.validation if args.command == "prepare" else None
    record = preflight(args.readiness.resolve(), validation)
    if args.command == "check":
        print("Readiness, frozen source/checkpoints and environment verified; no data opened.")
    else:
        prepare(
            args.output.resolve(),
            args.reservation,
            Path(str(record["registry"])),
            initiation=args.initiation,
            validation=validation,
            validation_audit=args.validation_audit,
        )
