import argparse
import csv
import hashlib
import io
import json
import random
import subprocess
import sys
import tarfile
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal, cast
from uuid import uuid4

from candidates import ProposalPolicy
from dataset import DEFAULT_MANIFEST
from heuristics import METHODS
from problem import BASES, mutate

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Job:
    policy: ProposalPolicy
    seed: int
    method: str = "energy"


@dataclass
class Running:
    job: Job
    process: subprocess.Popen[bytes]
    log: BinaryIO
    started: float


def prepare(
    output: Path,
    count: int,
    manifest: Path,
    exclusions: Path,
    workers: int,
    *,
    study: Literal["proposal", "heuristic"] = "proposal",
    extra_exclusions: tuple[Path, ...] = (),
) -> Path:
    if min(count, workers) < 1:
        raise ValueError("Cohort count and workers must be positive")
    version = "proposal-study-v1" if study == "proposal" else "heuristic-study-v1"
    run = output / (
        version + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    )
    run.mkdir(parents=True, exist_ok=False)
    (run / "status.json").write_text(json.dumps({"status": "preparing"}) + "\n")
    (run / "prepare.json").write_text(
        json.dumps(
            {
                "count": count,
                "workers": workers,
                "manifest": str(manifest),
                "exclusions": str(exclusions),
                "command": sys.argv,
                "study": study,
                "extra_exclusions": [str(p) for p in extra_exclusions],
            },
            indent=2,
        )
        + "\n"
    )
    try:
        spec = json.loads(manifest.read_bytes())
        if spec.get("reservation", "train") != "train" or spec.get("sealed", False):
            raise ValueError("Study preparation refuses reserved or sealed data")
        if manifest.resolve() == ROOT / "dataset.json":
            raise ValueError("Mixed historical archive is not a training input; run partitions.py")
        sources = {}
        source_hashes = {}
        for name in ("source_pool", "component_map", "frozen_problem"):
            content = (manifest.parent / spec[name]["path"]).read_bytes()
            checksum = hashlib.sha256(content).hexdigest()
            if checksum != spec[name]["sha256"]:
                raise ValueError(f"Pinned {name} checksum mismatch")
            sources[name] = content
            source_hashes[name] = checksum
        maps = {
            r["source_component"]: r
            for r in csv.DictReader(io.StringIO(sources["component_map"].decode()))
        }
        frozen = json.loads(sources["frozen_problem"])
        exclusion_bytes = exclusions.read_bytes()
        excluded = {r["sequence_id"] for r in csv.DictReader(io.StringIO(exclusion_bytes.decode()))}
        exclusion_sources = []
        for index, path in enumerate(extra_exclusions):
            content = path.read_bytes()
            excluded.update(r["sequence_id"] for r in csv.DictReader(io.StringIO(content.decode())))
            (run / f"extra-exclusions-{index}.csv").write_bytes(content)
            exclusion_sources.append(
                {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
            )
        rows = [
            r
            for r in csv.DictReader(io.StringIO(sources["source_pool"].decode()))
            if maps[r["source_component"]]["split"] == "train" and r["sequence_id"] not in excluded
        ]
        rows.sort(key=lambda r: r["sequence_id"])
        cohort_seed = 20261101 if study == "proposal" else 20261104
        random.Random(cohort_seed).shuffle(rows)
        if len(rows) < count:
            raise ValueError("Not enough eligible fresh train originals")
        selected = rows[:count]
        generated = []
        for row in selected:
            seq = row["sequence"]
            rng = random.Random(f"{frozen['seed']}:A:m3:{row['sequence_id']}")
            edits = tuple(
                sorted(
                    (i, rng.choice([b for b in BASES if b != seq[i]]))
                    for i in rng.sample(range(len(seq)), 3)
                )
            )
            generated.append(
                {
                    **row,
                    "family_group": maps[row["source_component"]]["full_component"],
                    "provisional_split": "train",
                    "protocol": "A",
                    "m": 3,
                    "instance_id": f"A:m3:{row['sequence_id']}",
                    "frozen_positions": json.dumps([i + 1 for i, b in edits]),
                    "damage_edits": json.dumps([[i + 1, b] for i, b in edits]),
                    "damaged_sequence": mutate(seq, edits),
                }
            )
        with (run / "input.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(generated[0]))
            writer.writeheader()
            writer.writerows(generated)
        (run / "excluded-originals.csv").write_bytes(exclusion_bytes)
        (run / "dataset-manifest.json").write_bytes(manifest.read_bytes())
        code_files = [
            *sorted(ROOT.glob("*.py")),
            ROOT / "pyproject.toml",
            ROOT / "uv.lock",
            ROOT / "dataset.json",
        ]
        jobs = [
            {"policy": policy, "seed": seed}
            for seed in (20261013, 20261014, 20261015)
            for policy in ("uniform", "mixed")
        ]
        if study == "heuristic":
            jobs = [
                {"policy": "uniform", "seed": seed, "method": method}
                for seed in (20261013, 20261014, 20261015)
                for method in METHODS
            ]
        random.Random(20261103).shuffle(jobs)
        plan = {
            "version": version,
            "originals": count,
            "workers": workers,
            "cohort_seed": cohort_seed,
            "mutation_seed": frozen["seed"],
            "proposal_seeds": [20261013, 20261014, 20261015],
            "policies": ["uniform", "mixed"] if study == "proposal" else ["uniform"],
            "budgets": [32, 128] if study == "proposal" else [32, 128, 512],
            "method": "energy",
            "methods": ["energy"] if study == "proposal" else list(METHODS),
            "compress_trace": study == "heuristic",
            "pool_size": 4096,
            "maximum_repairs": 3,
            "cohort_sequence_ids": [r["sequence_id"] for r in generated],
            "cohort_components": [r["family_group"] for r in generated],
            "excluded_originals": len(excluded),
            "excluded_sha256": hashlib.sha256(exclusion_bytes).hexdigest(),
            "extra_exclusions": exclusion_sources,
            "input_sha256": hashlib.sha256((run / "input.csv").read_bytes()).hexdigest(),
            "dataset_manifest": str(manifest.resolve()),
            "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "source_sha256": source_hashes,
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
            "jobs": jobs,
            "outcomes_used_for_selection": False,
            "mixed_rule": (
                "retain half of matched uniform pool; weighted unique draws; uniform fill"
            ),
            "weight": (
                "product 1/(1+nearest backbone distance to frozen/partner/changed-pair focus)"
            ),
            "weighted_attempt_cap": "max(100,20*remaining half-pool quota)",
            "primary_population": (
                "all disruptive originals; also report all raw attempts and obstructions"
            ),
            "uncertainty": (
                "paired original-weighted component bootstrap, conditional on three fixed seeds"
            ),
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 20261102,
            "wall_time": "concurrent child runs; not an isolated serial latency comparison",
        }
        if study == "heuristic":
            for key in ("method", "mixed_rule", "weight", "weighted_attempt_cap"):
                del plan[key]
            plan.update(
                {
                    "primary_budgets": [32, 128],
                    "secondary_budgets": [512],
                    "reference_method": "energy",
                    "comparisons": (
                        "all paired method differences; descriptive, no multiplicity correction"
                    ),
                    "length_bins": [[50, 79], [80, 109], [110, 150]],
                    "paired_fraction_bins": [[0.0, 0.4], [0.4, 0.6], [0.6, 1.01]],
                    "subgroups": (
                        "fixed length and target paired-nucleotide fraction bins; exploratory"
                    ),
                    "repair_sizes": "witness sizes among successes, not proven minimum edit counts",
                    "stopping": (
                        "fixed cohort and three seeds; no outcome-dependent expansion or tuning"
                    ),
                    "held_out": False,
                }
            )
        (run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        (run / "metadata.json").write_text(
            json.dumps(
                {
                    "python": sys.version,
                    "command": sys.argv,
                    "prepare_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                    ).strip(),
                    "plan_sha256": hashlib.sha256((run / "plan.json").read_bytes()).hexdigest(),
                },
                indent=2,
            )
            + "\n"
        )
        with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
            for path in code_files:
                archive.add(path, arcname=path.name)
        (run / "status.json").write_text(json.dumps({"status": "prepared"}) + "\n")
        print(run, flush=True)
        return run
    except BaseException as error:
        with (run / "prepare.log").open("w") as log:
            traceback.print_exc(file=log)
        (run / "status.json").write_text(
            json.dumps({"status": "failed", "error": repr(error)}) + "\n"
        )
        raise


def execute(run: Path) -> None:
    status = run / "status.json"
    if json.loads(status.read_text())["status"] != "prepared":
        raise ValueError("Only a prepared study can be started; never overwrite an old execution")
    running: list[Running] = []
    started = time.perf_counter()
    with (run / "console.log").open("w", buffering=1) as progress:
        try:
            plan = json.loads((run / "plan.json").read_text())
            metadata = json.loads((run / "metadata.json").read_text())
            if (
                hashlib.sha256((run / "plan.json").read_bytes()).hexdigest()
                != metadata["plan_sha256"]
            ):
                raise ValueError("Frozen plan changed")
            for filename, checksum in plan["code_sha256"].items():
                if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"Code changed after protocol freeze: {filename}")
            if hashlib.sha256((run / "input.csv").read_bytes()).hexdigest() != plan["input_sha256"]:
                raise ValueError("Frozen cohort changed")
            manifest = Path(plan["dataset_manifest"])
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != plan["dataset_manifest_sha256"]:
                raise ValueError("Dataset manifest changed")
            (run / "execution.json").write_text(
                json.dumps(
                    {
                        "commit": subprocess.check_output(
                            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                        ).strip(),
                        "status": subprocess.check_output(
                            ["git", "status", "--porcelain"], cwd=ROOT, text=True
                        ),
                        "started_utc": datetime.now(UTC).isoformat(),
                        "workers": plan["workers"],
                    },
                    indent=2,
                )
                + "\n"
            )
            status.write_text(json.dumps({"status": "running"}) + "\n")
            pending = [
                Job(cast(ProposalPolicy, j["policy"]), j["seed"], j.get("method", "energy"))
                for j in plan["jobs"]
            ]
            (run / "jobs").mkdir()
            completed = []
            with (run / "child-results.jsonl").open("w", buffering=1) as results:
                while pending or running:
                    while pending and len(running) < plan["workers"]:
                        job = pending.pop(0)
                        label = f"{job.policy}-{job.seed}"
                        if plan["version"] == "heuristic-study-v1":
                            label = f"{job.method}-{job.seed}"
                        log = (run / "jobs" / f"{label}.log").open("wb")
                        command = [
                            sys.executable,
                            str(ROOT / "benchmark.py"),
                            "--input",
                            str(run / "input.csv"),
                            "--output",
                            str(run / "children" / label),
                            "--limit",
                            str(plan["originals"]),
                            "--methods",
                            job.method,
                            "--budgets",
                            *[str(b) for b in plan["budgets"]],
                            "--seed",
                            str(job.seed),
                            "--proposal-policy",
                            job.policy,
                            "--pool-size",
                            str(plan["pool_size"]),
                            "--dataset-manifest",
                            str(manifest),
                        ]
                        if plan.get("compress_trace", False):
                            command.append("--compress-trace")
                        process = subprocess.Popen(
                            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                        )
                        running.append(Running(job, process, log, time.perf_counter()))
                        message = f"Started {label}"
                        progress.write(message + "\n")
                        print(message, flush=True)
                    finished = []
                    for child in running:
                        code = child.process.poll()
                        if code is None:
                            continue
                        child.log.close()
                        label = f"{child.job.policy}-{child.job.seed}"
                        if plan["version"] == "heuristic-study-v1":
                            label = f"{child.job.method}-{child.job.seed}"
                        if code != 0:
                            raise RuntimeError(
                                f"{label} failed with exit code {code}; inspect job log"
                            )
                        paths = list((run / "children" / label).iterdir())
                        if (
                            len(paths) != 1
                            or json.loads((paths[0] / "status.json").read_text())["status"]
                            != "completed"
                        ):
                            raise RuntimeError(f"{label} has no single completed child run")
                        record = {
                            "policy": child.job.policy,
                            "method": child.job.method,
                            "seed": child.job.seed,
                            "path": str(paths[0]),
                            "elapsed_seconds": time.perf_counter() - child.started,
                            "artifact_manifest_sha256": hashlib.sha256(
                                (paths[0] / "artifacts.sha256.json").read_bytes()
                            ).hexdigest(),
                        }
                        results.write(json.dumps(record) + "\n")
                        completed.append(record)
                        finished.append(child)
                        message = f"Completed {label}: {len(completed)}/{len(plan['jobs'])}"
                        progress.write(message + "\n")
                        print(message, flush=True)
                    running = [c for c in running if c not in finished]
                    if running:
                        time.sleep(0.2)
            status.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "jobs": len(completed),
                        "wall_seconds": time.perf_counter() - started,
                    }
                )
                + "\n"
            )
            (run / "artifacts.sha256.json").write_text(
                json.dumps(
                    {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in run.iterdir()
                        if p.is_file()
                        and p.name not in ("status.json", "console.log", "launcher.log")
                    },
                    indent=2,
                )
                + "\n"
            )
        except BaseException as error:
            for child in running:
                if child.process.poll() is None:
                    child.process.terminate()
                    child.process.wait()
                child.log.close()
            traceback.print_exc(file=progress)
            status.write_text(
                json.dumps(
                    {
                        "status": "interrupted"
                        if isinstance(error, KeyboardInterrupt)
                        else "failed",
                        "error": repr(error),
                    }
                )
                + "\n"
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--count", type=int, default=128)
    prep.add_argument("--workers", type=int, default=4)
    prep.add_argument("--study", choices=("proposal", "heuristic"), default="proposal")
    prep.add_argument("--extra-exclude", type=Path, nargs="*", default=[])
    prep.add_argument("--output", type=Path, default=ROOT / "runs")
    prep.add_argument("--dataset-manifest", type=Path, default=DEFAULT_MANIFEST)
    prep.add_argument(
        "--exclude",
        type=Path,
        default=ROOT.parent / "initial-research/multi-mutation-analysis/selected_originals.csv",
    )
    start = sub.add_parser("run")
    start.add_argument("directory", type=Path)
    start.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(
            args.output.resolve(),
            args.count,
            args.dataset_manifest.resolve(),
            args.exclude.resolve(),
            args.workers,
            study=cast(Literal["proposal", "heuristic"], args.study),
            extra_exclusions=tuple(p.resolve() for p in args.extra_exclude),
        )
    else:
        execute(args.directory.resolve())
        if args.analyze:
            plan = json.loads((args.directory / "plan.json").read_text())
            if plan["version"] == "heuristic-study-v1":
                from heuristic_results import summarize
            else:
                from proposal_results import summarize
            summarize(args.directory.resolve())
