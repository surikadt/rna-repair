import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import cast

from rna_repair.core.candidate_pools import checksum
from rna_repair.evaluation.evaluation_results import verify_artifacts
from rna_repair.evaluation.frozen_evaluation import ROOT, prepare


def preflight(readiness: Path, validation: Path | None = None) -> dict[str, object]:
    verify_artifacts(readiness.parent)
    record = json.loads(readiness.read_text())
    for name, expected in record["source_sha256"].items():
        if checksum(ROOT / name) != expected:
            raise ValueError(f"Source differs from audited readiness: {name}")
    for name, expected in record["packages"].items():
        if version(name) != expected:
            raise ValueError(f"Environment differs from audited readiness: {name}")
    if checksum(Path(record["registry"])) != record["registry_sha256"]:
        raise ValueError("Protocol registry differs from readiness")
    for field in ("rehearsal", "audit"):
        path = Path(record[field])
        if checksum(path / "artifacts.sha256.json") != record[f"{field}_manifest_sha256"]:
            raise ValueError("Rehearsal/audit identity changed")
        verify_artifacts(path)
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
    p.add_argument("reservation", choices=("validation", "test"))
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
