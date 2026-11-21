import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import traceback
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = ROOT / "dataset.json"
PARTITIONS = ROOT / "data/splits-v1"


def internal_split(component: str) -> str:
    digest = hashlib.sha256(f"20261107:train-development-v1:{component}".encode()).digest()
    return "dev" if int.from_bytes(digest[:8], "big") % 5 == 0 else "fit"


def build(destination: Path = PARTITIONS, source_manifest: Path = SOURCE_MANIFEST) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    status = destination / "status.json"
    status.write_text(json.dumps({"status": "building"}) + "\n")
    (destination / "source-manifest.json").write_bytes(source_manifest.read_bytes())
    (destination / "partition-source.py").write_bytes(Path(__file__).read_bytes())
    try:
        spec = json.loads(source_manifest.read_text())
        sources = {}
        for name in ("source_pool", "component_map", "frozen_problem"):
            content = (source_manifest.parent / spec[name]["path"]).read_bytes()
            if hashlib.sha256(content).hexdigest() != spec[name]["sha256"]:
                raise ValueError(f"Pinned source changed: {name}")
            sources[name] = content
        mapping = list(csv.DictReader(io.StringIO(sources["component_map"].decode())))
        components = {r["source_component"]: r for r in mapping}
        rows = list(csv.DictReader(io.StringIO(sources["source_pool"].decode())))
        if len({r["sequence_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate source IDs")
        owners: dict[str, str] = {}
        sequences: dict[str, str] = {}
        grouped: dict[str, list[dict[str, str]]] = {
            s: [] for s in ("train", "validation", "test", "quarantine")
        }
        for row in rows:
            component = components[row["source_component"]]
            split = component["split"]
            if split not in grouped:
                raise ValueError(f"Unexpected reservation: {split}")
            group = component["full_component"]
            if group in owners and owners[group] != split:
                raise ValueError("Related-RNA component crosses reservations")
            if row["sequence"] in sequences and sequences[row["sequence"]] != split:
                raise ValueError("Exact sequence crosses reservations")
            owners[group] = split
            sequences[row["sequence"]] = split
            grouped[split].append(row)
        (destination / "frozen_problem.json").write_bytes(sources["frozen_problem"])
        catalog = {}
        for split, selected in grouped.items():
            folder = destination / split
            folder.mkdir()
            with (folder / "source.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(selected)
            selected_components = {r["source_component"] for r in selected}
            with (folder / "components.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(mapping[0]))
                writer.writeheader()
                writer.writerows(r for r in mapping if r["source_component"] in selected_components)
            manifest = {"schema_version": 1, "reservation": split, "sealed": split != "train"}
            for name, filename in (
                ("source_pool", "source.csv"),
                ("component_map", "components.csv"),
                ("frozen_problem", "../frozen_problem.json"),
            ):
                path = folder / filename
                manifest[name] = {
                    "path": filename,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            catalog[split] = {
                "originals": len(selected),
                "components": len(
                    {components[r["source_component"]]["full_component"] for r in selected}
                ),
                "manifest": str((folder / "manifest.json").relative_to(destination)),
                "manifest_sha256": hashlib.sha256(
                    (folder / "manifest.json").read_bytes()
                ).hexdigest(),
                "sealed": split != "train",
            }
            for filename in ("source.csv", "components.csv"):
                (folder / filename).chmod(0o444 if split == "train" else 0)
            (folder / "manifest.json").chmod(0o444)
        with (destination / "train/internal_components.csv").open("w", newline="") as stream:
            assignments = csv.writer(stream)
            assignments.writerow(["component", "subset"])
            assignments.writerows(
                (c, internal_split(c)) for c in sorted(owners) if owners[c] == "train"
            )
        (destination / "train/internal_components.csv").chmod(0o444)
        (destination / "catalog.json").write_text(
            json.dumps(
                {
                    "version": "splits-v1",
                    "created_utc": datetime.now(UTC).isoformat(),
                    "source_manifest_sha256": hashlib.sha256(
                        source_manifest.read_bytes()
                    ).hexdigest(),
                    "source_sha256": {name: spec[name]["sha256"] for name in sources},
                    "reservations": catalog,
                    "train_internal_policy": (
                        "sha256 20261107:train-development-v1:<full_component>; "
                        "first 8 bytes modulo 5 = 0 gives dev, otherwise fit"
                    ),
                    "train_internal_components": dict(
                        Counter(internal_split(c) for c in owners if owners[c] == "train")
                    ),
                    "source_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                    ).strip(),
                    "command": sys.argv,
                },
                indent=2,
            )
            + "\n"
        )
        status.write_text(json.dumps({"status": "completed"}) + "\n")
        (destination / "build.log").write_text(json.dumps(catalog, indent=2) + "\n")
        print(json.dumps(catalog, indent=2))
    except BaseException as error:
        (destination / "build.log").write_text(traceback.format_exc())
        status.write_text(json.dumps({"status": "failed", "error": repr(error)}) + "\n")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PARTITIONS)
    args = parser.parse_args()
    build(args.output.resolve())
