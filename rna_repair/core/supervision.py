import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import tarfile
import time
import traceback
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import RNA

from rna_repair.core.dataset import DEFAULT_MANIFEST, load_dataset
from rna_repair.core.folding import fold
from rna_repair.core.partitions import internal_split
from rna_repair.core.problem import BASES, PAIRS, Edits, Instance, mutate, pairs
from rna_repair.source import project_source_files

ROOT = Path(__file__).resolve().parents[2]
SOURCE_RUN = ROOT / "runs/heuristic-study-v1-20261104T090444-80ff9280"
Subset = Literal["fit", "dev"]


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Label:
    edits: Edits
    restores: bool
    structure: str
    job: str
    trace_line: int


@dataclass(frozen=True)
class TrainingExample:
    instance: Instance
    edits: Edits
    restores: bool


def prepare(source: Path, output: Path, count: int, manifest: Path) -> Path:
    if count < 1:
        raise ValueError("Pilot size must be positive")
    spec = json.loads(manifest.read_text())
    if spec.get("reservation") != "train" or spec.get("sealed"):
        raise ValueError("Pilot requires the explicit unsealed train-only manifest")
    if json.loads((source / "status.json").read_text())["status"] != "completed":
        raise ValueError("Source study must be complete")
    source_plan = json.loads((source / "plan.json").read_text())
    if source_plan["version"] != "heuristic-study-v1":
        raise ValueError("Expected the frozen seven-method source study")
    if checksum(source / "input.csv") != source_plan["input_sha256"]:
        raise ValueError("Source cohort changed")
    with (source / "input.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda r: r["sequence_id"])
    random.Random(20261107).shuffle(rows)
    if len(rows) < count:
        raise ValueError("Not enough source originals")
    selected = rows[:count]
    jobs = [
        j
        for j in map(json.loads, (source / "child-results.jsonl").read_text().splitlines())
        if j["seed"] == 20261013 and j["method"] in ("random", "local", "energy")
    ]
    if {j["method"] for j in jobs} != {"random", "local", "energy"} or len(jobs) != 3:
        raise ValueError("Missing fixed source jobs")
    run = output / (
        "supervision-pilot-v1-"
        + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        + "-"
        + uuid4().hex[:8]
    )
    run.mkdir(parents=True, exist_ok=False)
    (run / "status.json").write_text(json.dumps({"status": "preparing"}) + "\n")
    try:
        with (run / "input.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
        assignments = {r["instance_id"]: internal_split(r["family_group"]) for r in selected}
        files = project_source_files(ROOT)
        plan = {
            "version": "supervision-pilot-v1",
            "originals": count,
            "cohort_seed": 20261107,
            "source_run": str(source),
            "source_plan_sha256": checksum(source / "plan.json"),
            "source_jobs": sorted(jobs, key=lambda j: j["method"]),
            "source_budgets": [32, 128, 512],
            "source_seed": 20261013,
            "proposal_mixture": (
                "all actually folded candidates from uniform-compatible random, local and energy "
                "searches; natural frequency, deduplicated, no class balancing"
            ),
            "manifest": str(manifest),
            "manifest_sha256": checksum(manifest),
            "internal_components_file": str(manifest.parent / "internal_components.csv"),
            "internal_components_sha256": checksum(manifest.parent / "internal_components.csv"),
            "input_sha256": checksum(run / "input.csv"),
            "instance_subsets": assignments,
            "selection_used_outcomes": False,
            "internal_split": (
                "whole-component deterministic 80/20 hash reservation within official train; "
                "dev is not official validation"
            ),
            "labels": (
                "restores means exact returned MFE equals target; untested candidates unlabelled; "
                "failures do not label instance feasibility"
            ),
            "verification": (
                "all source positive results require recorded fresh source verification; "
                "independently refold every unique positive candidate before publication"
            ),
            "held_out_access": "none; official validation/test/quarantine remain sealed",
            "code_sha256": {str(p.relative_to(ROOT)): checksum(p) for p in files},
        }
        (run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        (run / "metadata.json").write_text(
            json.dumps(
                {
                    "plan_sha256": checksum(run / "plan.json"),
                    "command": sys.argv,
                    "python": sys.version,
                    "viennarna": RNA.__version__,
                    "commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                    ).strip(),
                },
                indent=2,
            )
            + "\n"
        )
        with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
            for path in files:
                archive.add(path, arcname=str(path.relative_to(ROOT)))
        (run / "status.json").write_text(json.dumps({"status": "prepared"}) + "\n")
        print(run, flush=True)
        return run
    except BaseException as error:
        (run / "prepare-error.log").write_text(traceback.format_exc())
        (run / "status.json").write_text(
            json.dumps({"status": "failed", "error": repr(error)}) + "\n"
        )
        raise


def execute(run: Path) -> None:
    if json.loads((run / "status.json").read_text())["status"] != "prepared":
        raise ValueError("Only a prepared pilot may execute; never overwrite a run")
    started = time.perf_counter()
    with (run / "console.log").open("w", buffering=1) as log:
        with (
            contextlib.ExitStack() as stack,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            for descriptor in (1, 2):
                saved = os.dup(descriptor)
                stack.callback(os.close, saved)
                stack.callback(os.dup2, saved, descriptor)
                os.dup2(log.fileno(), descriptor)
            try:
                plan = json.loads((run / "plan.json").read_text())
                metadata = json.loads((run / "metadata.json").read_text())
                if checksum(run / "plan.json") != metadata["plan_sha256"]:
                    raise ValueError("Frozen pilot plan changed")
                for name, expected in plan["code_sha256"].items():
                    if checksum(ROOT / name) != expected:
                        raise ValueError(f"Code changed after freeze: {name}")
                manifest = Path(plan["manifest"])
                for path, expected in (
                    (manifest, plan["manifest_sha256"]),
                    (Path(plan["internal_components_file"]), plan["internal_components_sha256"]),
                    (run / "input.csv", plan["input_sha256"]),
                ):
                    if checksum(path) != expected:
                        raise ValueError(f"Frozen pilot input changed: {path}")
                (run / "status.json").write_text(json.dumps({"status": "running"}) + "\n")
                data = load_dataset(run / "input.csv", plan["originals"], manifest)
                instances = {i.id: i for i in data.instances}
                if len(instances) != plan["originals"]:
                    raise ValueError("Pilot contains fewer originals than specified")
                with Path(plan["internal_components_file"]).open() as stream:
                    assignments = {r["component"]: r["subset"] for r in csv.DictReader(stream)}
                for instance in instances.values():
                    if assignments[instance.component] != internal_split(instance.component):
                        raise ValueError("Internal component assignment changed")
                    if plan["instance_subsets"][instance.id] != assignments[instance.component]:
                        raise ValueError("Pilot crosses internal component reservations")
                (run / "dataset-validation.json").write_text(
                    json.dumps(asdict(data.validation), indent=2) + "\n"
                )
                labels: dict[tuple[str, str], Label] = {}
                disruptive: dict[str, bool] = {}
                source_counts: Counter[str] = Counter()
                source_verified = 0
                for job in plan["source_jobs"]:
                    child = Path(job["path"])
                    if checksum(child / "artifacts.sha256.json") != job["artifact_manifest_sha256"]:
                        raise ValueError("Source child manifest changed")
                    artifacts = json.loads((child / "artifacts.sha256.json").read_text())
                    for name, expected in artifacts.items():
                        if checksum(child / name) != expected:
                            raise ValueError(f"Source artifact changed: {child / name}")
                    config = json.loads((child / "config.json").read_text())
                    if (
                        config["methods"] != [job["method"]]
                        or config["seed"] != plan["source_seed"]
                        or config["budgets"] != plan["source_budgets"]
                    ):
                        raise ValueError("Source configuration differs from pilot plan")
                    results = {
                        (r["instance_id"], r["budget"]): r
                        for r in map(json.loads, (child / "results.jsonl").read_text().splitlines())
                        if r["instance_id"] in instances
                    }
                    if len(results) != len(instances) * 3:
                        raise ValueError("Missing selected source results")
                    verified: Counter[tuple[str, int]] = Counter()
                    with gzip.open(child / "folds.jsonl.gz", "rt") as trace:
                        for number, line in enumerate(trace, 1):
                            if '"kind": "energy"' in line:
                                continue
                            event = json.loads(line)
                            iid = event["instance_id"]
                            if iid not in instances:
                                continue
                            instance = instances[iid]
                            row = results[iid, event["budget"]]
                            if event["method"] != job["method"] or event["kind"] != "mfe":
                                raise ValueError("Unexpected source event")
                            if event["phase"] == "verification":
                                if (
                                    not row["success"]
                                    or event["cached"]
                                    or event["structure"] != instance.target
                                    or event["sequence"]
                                    != mutate(
                                        instance.damaged, tuple((i, b) for i, b in row["repair"])
                                    )
                                ):
                                    raise ValueError("Invalid source verification")
                                verified[iid, event["budget"]] += 1
                                continue
                            if event["phase"] != "search":
                                raise ValueError("Unexpected source phase")
                            sequence = event["sequence"]
                            if sequence == instance.damaged:
                                observed = event["structure"] != instance.target
                                if iid in disruptive and disruptive[iid] != observed:
                                    raise ValueError("Inconsistent damaged MFE")
                                disruptive[iid] = observed
                                continue
                            edits = tuple(
                                (i, b)
                                for i, (a, b) in enumerate(
                                    zip(instance.damaged, sequence, strict=True)
                                )
                                if a != b
                            )
                            if not 1 <= len(edits) <= 3 or any(
                                i in instance.frozen for i, _ in edits
                            ):
                                raise ValueError("Invalid source candidate")
                            restores = event["structure"] == instance.target
                            if restores and (
                                not row["success"]
                                or sequence
                                != mutate(instance.damaged, tuple((i, b) for i, b in row["repair"]))
                            ):
                                raise ValueError(
                                    "Positive candidate is not the verified source witness"
                                )
                            key = iid, sequence
                            if key in labels and labels[key].structure != event["structure"]:
                                raise ValueError("Conflicting labels for one candidate")
                            source_counts[job["method"]] += 1
                            if key not in labels:
                                labels[key] = Label(
                                    edits, restores, event["structure"], job["method"], number
                                )
                    for key, row in results.items():
                        if verified[key] != int(row["success"]):
                            raise ValueError("Missing or duplicated source verification")
                        if row["disruptive"] != disruptive[key[0]]:
                            raise ValueError("Inconsistent source disruption label")
                    source_verified += sum(verified.values())
                    print(
                        f"Extracted {job['method']}: {len(labels)} unique candidates so far",
                        flush=True,
                    )
                fresh_verified = 0
                with (run / "positive-verification.jsonl").open("w") as verification:
                    for (iid, sequence), label in labels.items():
                        if label.restores:
                            prediction = fold(sequence)
                            if prediction.structure != instances[iid].target:
                                raise ValueError("Fresh positive verification failed")
                            verification.write(
                                json.dumps(
                                    {"instance_id": iid, "sequence": sequence, **asdict(prediction)}
                                )
                                + "\n"
                            )
                            fresh_verified += 1
                summary = {}
                for subset in ("fit", "dev"):
                    folder = run / subset
                    folder.mkdir()
                    selected = {
                        iid: i
                        for iid, i in instances.items()
                        if plan["instance_subsets"][iid] == subset
                    }
                    (folder / "instances.json").write_text(
                        json.dumps(
                            [{**asdict(i), "frozen": sorted(i.frozen)} for i in selected.values()],
                            indent=2,
                        )
                        + "\n"
                    )
                    counts: Counter[str] = Counter()
                    positive_counts: Counter[str] = Counter()
                    sizes: Counter[int] = Counter()
                    with (
                        gzip.open(folder / "candidates.jsonl.gz", "wt") as output,
                        gzip.open(folder / "lineage.jsonl.gz", "wt") as lineage,
                    ):
                        for (iid, _sequence), label in labels.items():
                            if iid not in selected:
                                continue
                            output.write(
                                json.dumps(
                                    {
                                        "instance_id": iid,
                                        "edits": label.edits,
                                        "restores": label.restores,
                                    }
                                )
                                + "\n"
                            )
                            lineage.write(
                                json.dumps(
                                    {
                                        "instance_id": iid,
                                        "edits": label.edits,
                                        "first_source_method": label.job,
                                        "trace_line": label.trace_line,
                                    }
                                )
                                + "\n"
                            )
                            counts[iid] += 1
                            positive_counts[iid] += label.restores
                            sizes[len(label.edits)] += 1
                    cases = []
                    for iid, instance in selected.items():
                        obstruction = any(
                            a in instance.frozen
                            and b in instance.frozen
                            and instance.damaged[a] + instance.damaged[b] not in PAIRS
                            for a, b in pairs(instance.target)
                        )
                        state = (
                            "already_target"
                            if not disruptive[iid]
                            else "witness"
                            if positive_counts[iid]
                            else "frozen_pair_obstruction"
                            if obstruction
                            else "unknown"
                        )
                        cases.append(
                            {
                                "instance_id": iid,
                                "component": instance.component,
                                "disruptive": disruptive[iid],
                                "feasibility": state,
                                "candidate_labels": counts[iid],
                                "positive_labels": positive_counts[iid],
                            }
                        )
                    (folder / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
                    summary[subset] = {
                        "originals": len(selected),
                        "components": len({i.component for i in selected.values()}),
                        "unique_candidates": sum(counts.values()),
                        "positives": sum(positive_counts.values()),
                        "negatives": sum(counts.values()) - sum(positive_counts.values()),
                        "originals_with_labels": sum(counts[iid] > 0 for iid in selected),
                        "originals_with_positive_candidates": sum(
                            positive_counts[iid] > 0 for iid in selected
                        ),
                        "candidate_edit_counts": dict(sizes),
                        "feasibility": dict(Counter(c["feasibility"] for c in cases)),
                    }
                report = {
                    "originals": len(instances),
                    "subsets": summary,
                    "unique_candidates": len(labels),
                    "source_candidate_observations": dict(source_counts),
                    "source_fresh_verification_records_checked": source_verified,
                    "fresh_positive_verification_folds": fresh_verified,
                    "offline_original_validation_folds": len(instances),
                    "label_generation_search_folds": 0,
                    "wall_seconds": time.perf_counter() - started,
                    "held_out_outcomes_accessed": False,
                    "class_balance": (
                        "natural unbalanced, deduplicated evaluated candidates; no resampling"
                    ),
                    "limitations": (
                        "policy-selected, success-truncated observational labels; "
                        "candidate yield is not full-pool recall; no instance optimality labels"
                    ),
                }
                (run / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
                (run / "artifacts.sha256.json").write_text(
                    json.dumps(
                        {
                            str(p.relative_to(run)): checksum(p)
                            for p in run.rglob("*")
                            if p.is_file() and p.name not in ("status.json", "console.log")
                        },
                        indent=2,
                    )
                    + "\n"
                )
                (run / "status.json").write_text(
                    json.dumps(
                        {"status": "completed", "wall_seconds": time.perf_counter() - started}
                    )
                    + "\n"
                )
                print(json.dumps(report, indent=2), flush=True)
            except BaseException as error:
                traceback.print_exc(file=log)
                (run / "status.json").write_text(
                    json.dumps({"status": "failed", "error": repr(error)}) + "\n"
                )
                raise


def load_examples(run: Path, subset: Subset) -> Iterator[TrainingExample]:
    if subset not in ("fit", "dev"):
        raise ValueError("Only official-train fit/dev supervision can be loaded")
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Supervision run must be complete")
    artifacts = json.loads((run / "artifacts.sha256.json").read_text())
    for name in ("plan.json", f"{subset}/instances.json", f"{subset}/candidates.jsonl.gz"):
        if checksum(run / name) != artifacts[name]:
            raise ValueError(f"Changed supervision artifact: {name}")
    plan = json.loads((run / "plan.json").read_text())
    if plan["held_out_access"] != "none; official validation/test/quarantine remain sealed":
        raise ValueError("Unsupported supervision reservation")
    instances = {}
    for row in json.loads((run / subset / "instances.json").read_text()):
        instance = Instance(
            row["id"],
            row["sequence_id"],
            row["component"],
            row["damaged"],
            row["target"],
            frozenset(row["frozen"]),
        )
        if (
            internal_split(instance.component) != subset
            or plan["instance_subsets"][instance.id] != subset
        ):
            raise ValueError("Related component belongs to the other internal subset")
        instances[instance.id] = instance
    with gzip.open(run / subset / "candidates.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if (
                set(row) != {"instance_id", "edits", "restores"}
                or type(row["restores"]) is not bool
            ):
                raise ValueError("Unexpected candidate training schema")
            instance = instances[row["instance_id"]]
            edits = tuple((i, b) for i, b in row["edits"])
            if (
                not 1 <= len(edits) <= 3
                or len({i for i, _ in edits}) != len(edits)
                or any(
                    type(i) is not int
                    or not 0 <= i < len(instance.damaged)
                    or b not in BASES
                    or i in instance.frozen
                    or instance.damaged[i] == b
                    for i, b in edits
                )
            ):
                raise ValueError("Invalid training edits")
            mutate(instance.damaged, edits)
            yield TrainingExample(instance, edits, row["restores"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    prep.add_argument("--output", type=Path, default=ROOT / "runs")
    prep.add_argument("--count", type=int, default=500)
    prep.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    start = sub.add_parser("run")
    start.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(
            args.source_run.resolve(), args.output.resolve(), args.count, args.manifest.resolve()
        )
    else:
        execute(args.directory.resolve())
