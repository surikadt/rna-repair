import argparse
import contextlib
import gzip
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import cast
from uuid import uuid4

import RNA

from candidates import ProposalPolicy
from dataset import DEFAULT_MANIFEST, load_dataset
from folding import model
from heuristics import METHODS, Method, Oracle, Result, search
from problem import mutate

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    input: Path
    output: Path
    limit: int
    methods: tuple[Method, ...]
    budgets: tuple[int, ...]
    max_edits: int
    pool_size: int
    seed: int
    beam_width: int = 8
    beam_expansions: int = 4
    dataset_manifest: Path = DEFAULT_MANIFEST
    proposal_policy: ProposalPolicy = "uniform"
    compress_trace: bool = False


def main(config: Config) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid4().hex[:8]
    run_dir = config.output / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    status_path = run_dir / "status.json"
    status_path.write_text(json.dumps({"status": "running", "run_id": run_id}, indent=2) + "\n")
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.INFO)
    original_stderr = os.fdopen(os.dup(2), "w", buffering=1)
    console = logging.StreamHandler(original_stderr)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(console)
    start = time.perf_counter()
    print(f"Run directory: {run_dir}", flush=True)
    with (run_dir / "console.log").open("w", buffering=1) as log:
        file_handler = logging.StreamHandler(log)
        file_handler.setFormatter(console.formatter)
        logger.addHandler(file_handler)
        with (
            contextlib.ExitStack() as streams,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            for descriptor in (1, 2):
                saved = os.dup(descriptor)
                streams.callback(os.close, saved)
                streams.callback(os.dup2, saved, descriptor)
                os.dup2(log.fileno(), descriptor)
            try:
                (run_dir / "config.json").write_text(
                    json.dumps(asdict(config), indent=2, default=str) + "\n"
                )
                source_files = sorted(
                    p
                    for p in ROOT.rglob("*")
                    if p.is_file()
                    and not set(p.relative_to(ROOT).parts)
                    & {
                        ".git",
                        ".venv",
                        ".cache",
                        ".pytest_cache",
                        ".mypy_cache",
                        ".ruff_cache",
                        "__pycache__",
                        "runs",
                        "data",
                        "checkpoints",
                    }
                    and (
                        p.suffix in {".py", ".toml", ".md", ".lock", ".ipynb"}
                        or p.name in {".gitignore", "dataset.json"}
                    )
                )
                with tarfile.open(run_dir / "source.tar.gz", "w:gz") as archive:
                    for path in source_files:
                        archive.add(path, arcname=path.relative_to(ROOT))
                git_state: dict[str, str] = {}
                for label, command in {
                    "commit": ["git", "rev-parse", "HEAD"],
                    "status": ["git", "status", "--porcelain"],
                    "diff": ["git", "diff", "HEAD"],
                }.items():
                    git_result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
                    git_state[label] = (
                        git_result.stdout if git_result.returncode == 0 else git_result.stderr
                    )
                try:
                    gpu = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    gpu_status = {
                        "exit_code": gpu.returncode,
                        "stdout": gpu.stdout,
                        "stderr": gpu.stderr,
                    }
                except (FileNotFoundError, subprocess.TimeoutExpired) as error:
                    gpu_status = {"error": str(error)}
                metadata = {
                    "run_id": run_id,
                    "command": sys.argv,
                    "python": sys.version,
                    "executable": sys.executable,
                    "platform": platform.platform(),
                    "processor": platform.processor(),
                    "gpu": gpu_status,
                    "packages": {d.metadata["Name"]: d.version for d in distributions()},
                    "git": git_state,
                    "viennarna": RNA.__version__,
                    "fold_settings": {
                        name: getattr(model(), name)
                        for name in (
                            "temperature",
                            "dangles",
                            "salt",
                            "noLP",
                            "noGU",
                            "noGUclosure",
                            "min_loop_size",
                            "gquad",
                            "circ",
                            "energy_set",
                            "special_hp",
                        )
                    },
                    "indexing": "zero-based positions in internal objects and repair results",
                    "verification_folds": "separate fresh calls, excluded from search budgets",
                    "wall_time": "includes synchronous trace logging and candidate planning",
                    "schema_version": 4,
                    "search_policy": "equal-forward-shell-v1",
                    "pool_policy": config.proposal_policy,
                    "proposal_weight": "product 1/(1 + nearest backbone distance to focus)",
                    "timing": "overhead_seconds = wall - MFE - energy evaluation; includes logging",
                    "portfolio": (
                        "cold half energy, quarter local, remainder beam; unused calls to beam"
                    ),
                }
                (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                if RNA.__version__ != "2.7.2":
                    raise RuntimeError(f"Expected ViennaRNA 2.7.2, found {RNA.__version__}")
                if min(config.limit, config.pool_size, *config.budgets) < 1:
                    raise ValueError("Instance count, pool size and fold budgets must be positive")
                if config.max_edits not in (1, 2, 3):
                    raise ValueError("Repair budget must be 1, 2 or 3")
                if min(config.beam_width, config.beam_expansions) < 1:
                    raise ValueError("Beam width and expansions must be positive")
                if len(set(config.methods)) != len(config.methods):
                    raise ValueError("Methods must not be repeated")
                if len(set(config.budgets)) != len(config.budgets):
                    raise ValueError("Budgets must not be repeated")
                input_copy = run_dir / "input.csv"
                shutil.copyfile(config.input, input_copy)
                shutil.copyfile(config.dataset_manifest, run_dir / "dataset-manifest.json")
                dataset = load_dataset(input_copy, config.limit, config.dataset_manifest)
                instances = dataset.instances
                (run_dir / "dataset-validation.json").write_text(
                    json.dumps(asdict(dataset.validation), indent=2) + "\n"
                )
                (run_dir / "instances.json").write_text(
                    json.dumps(
                        [
                            {**asdict(instance), "frozen": sorted(instance.frozen)}
                            for instance in instances
                        ],
                        indent=2,
                    )
                    + "\n"
                )
                logger.info("Loaded %d development instances", len(instances))
                results: list[Result] = []
                with (
                    (
                        gzip.open(run_dir / "folds.jsonl.gz", "wt", compresslevel=1)
                        if config.compress_trace
                        else (run_dir / "folds.jsonl").open("w", buffering=1)
                    ) as trace,
                    (run_dir / "results.jsonl").open("w", buffering=1) as output,
                ):
                    for instance in instances:
                        for method in config.methods:
                            for budget in config.budgets:
                                result = search(
                                    instance,
                                    method,
                                    budget,
                                    config.max_edits,
                                    config.pool_size,
                                    config.seed,
                                    trace,
                                    beam_width=config.beam_width,
                                    beam_expansions=config.beam_expansions,
                                    proposal_policy=config.proposal_policy,
                                )
                                if result.repair is not None:
                                    edits = result.repair
                                    if (
                                        len(edits) > config.max_edits
                                        or len({i for i, _ in edits}) != len(edits)
                                        or any(i in instance.frozen for i, _ in edits)
                                        or any(instance.damaged[i] == b for i, b in edits)
                                    ):
                                        raise RuntimeError(f"Invalid repair: {instance.id}")
                                    verifier = Oracle(instance.id, method, budget, trace)
                                    verified = verifier.get(
                                        mutate(instance.damaged, edits), phase="verification"
                                    )
                                    if verified.structure != instance.target:
                                        raise RuntimeError(
                                            f"Repair verification failed: {instance.id}"
                                        )
                                output.write(json.dumps(asdict(result)) + "\n")
                                output.flush()
                                results.append(result)
                                logger.info(
                                    "%s %s budget=%d folds=%d success=%s",
                                    instance.id,
                                    method,
                                    budget,
                                    result.folds,
                                    result.success,
                                )
                grouped: dict[tuple[Method, int], list[Result]] = defaultdict(list)
                for result in results:
                    grouped[result.method, result.budget].append(result)
                summary = []
                for (method, budget), rows in grouped.items():
                    disruptive = [r for r in rows if r.disruptive]
                    summary.append(
                        {
                            "method": method,
                            "budget": budget,
                            "instances": len(rows),
                            "successes": sum(r.success for r in rows),
                            "disruptive_instances": len(disruptive),
                            "disruptive_successes": sum(r.success for r in disruptive),
                            "search_folds": sum(r.folds for r in rows),
                            "verification_folds": sum(r.success for r in rows),
                            "search_wall_seconds": sum(r.wall_seconds for r in rows),
                            "mfe_seconds": sum(r.fold_seconds for r in rows),
                            "energy_evaluations": sum(r.energy_evaluations for r in rows),
                            "energy_seconds": sum(r.energy_seconds for r in rows),
                            "overhead_seconds": sum(r.overhead_seconds for r in rows),
                        }
                    )
                (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                artifacts = {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in run_dir.iterdir()
                    if p.is_file() and p.name not in {"status.json", "console.log"}
                }
                (run_dir / "artifacts.sha256.json").write_text(
                    json.dumps(artifacts, indent=2) + "\n"
                )
                status_path.write_text(
                    json.dumps(
                        {
                            "status": "completed",
                            "run_id": run_id,
                            "wall_seconds": time.perf_counter() - start,
                            "results": len(results),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                logger.info("Completed %d method/budget results", len(results))
            except BaseException as error:
                logger.exception("Run failed")
                status_path.write_text(
                    json.dumps(
                        {
                            "status": "interrupted"
                            if isinstance(error, KeyboardInterrupt)
                            else "failed",
                            "run_id": run_id,
                            "error": repr(error),
                            "wall_seconds": time.perf_counter() - start,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                raise
            finally:
                logger.removeHandler(file_handler)
                logger.removeHandler(console)
                original_stderr.close()
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--budgets", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--max-edits", type=int, default=3)
    parser.add_argument("--pool-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--beam-expansions", type=int, default=4)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--proposal-policy", choices=("uniform", "mixed"), default="uniform")
    parser.add_argument("--compress-trace", action="store_true")
    args = parser.parse_args()
    main(
        Config(
            args.input.resolve(),
            args.output.resolve(),
            args.limit,
            cast(tuple[Method, ...], tuple(args.methods)),
            tuple(args.budgets),
            args.max_edits,
            args.pool_size,
            args.seed,
            args.beam_width,
            args.beam_expansions,
            args.dataset_manifest.resolve(),
            cast(ProposalPolicy, args.proposal_policy),
            args.compress_trace,
        )
    )
