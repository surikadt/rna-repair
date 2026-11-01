import argparse
import contextlib
import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import uuid4

import RNA

from candidates import CompatibleSpace, ProposalPolicy, propose
from dataset import DEFAULT_MANIFEST, load_dataset
from folding import Fold
from heuristics import Oracle, Ranking
from problem import mutate

ROOT = Path(__file__).resolve().parent


def main(source_run: Path, limit: int, manifest: Path, output: Path = ROOT / "runs") -> Path:
    run = output / (
        "coverage-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    )
    run.mkdir(parents=True, exist_ok=False)
    status = run / "status.json"
    status.write_text(json.dumps({"status": "running"}) + "\n")
    logger = logging.getLogger(str(run))
    logger.setLevel(logging.INFO)
    original_stderr = os.fdopen(os.dup(2), "w", buffering=1)
    handler = logging.StreamHandler(original_stderr)
    logger.addHandler(handler)
    print(f"Coverage run: {run}", flush=True)
    with (run / "console.log").open("w", buffering=1) as log:
        file_handler = logging.StreamHandler(log)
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
                config = {
                    "source_run": str(source_run),
                    "limit": limit,
                    "manifest": str(manifest),
                    "selection": "fixed prefix; no repair-success or baseline-failure filtering",
                    "task": "exhaustively fold the existing bounded pools",
                }
                (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
                (run / "metadata.json").write_text(
                    json.dumps(
                        {
                            "python": sys.version,
                            "viennarna": RNA.__version__,
                            "source_commit": subprocess.check_output(
                                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                            ).strip(),
                            "source_status": subprocess.check_output(
                                ["git", "status", "--porcelain"], cwd=ROOT, text=True
                            ),
                            "command": sys.argv,
                            "cached_predictions": (
                                "offline reuse from source run; no budget-matched search claim"
                            ),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
                    for path in sorted(ROOT.glob("*.py")):
                        archive.add(path, arcname=path.name)
                    for path in (ROOT / "uv.lock", ROOT / "pyproject.toml", manifest):
                        archive.add(path, arcname=path.name)
                if json.loads((source_run / "status.json").read_text())["status"] != "completed":
                    raise ValueError("Coverage requires a completed source run")
                for name, expected in json.loads(
                    (source_run / "artifacts.sha256.json").read_text()
                ).items():
                    if hashlib.sha256((source_run / name).read_bytes()).hexdigest() != expected:
                        raise ValueError(f"Source artifact checksum mismatch: {name}")
                source_config = json.loads((source_run / "config.json").read_text())
                policy = source_config.get("proposal_policy", "uniform")
                if policy not in ("uniform", "mixed"):
                    raise ValueError("Unknown source proposal policy")
                with tarfile.open(source_run / "source.tar.gz") as archive:
                    member = archive.extractfile("candidates.py")
                    if member is None or member.read() != (ROOT / "candidates.py").read_bytes():
                        raise ValueError("Pool generator differs from the source run snapshot")
                shutil.copyfile(source_run / "input.csv", run / "input.csv")
                dataset = load_dataset(run / "input.csv", limit, manifest)
                (run / "dataset-validation.json").write_text(
                    json.dumps(asdict(dataset.validation), indent=2) + "\n"
                )
                instance_ids = {i.id for i in dataset.instances}
                recorded_ids = {
                    i["id"] for i in json.loads((source_run / "instances.json").read_text())
                }
                if not instance_ids <= recorded_ids:
                    raise ValueError("Selection extends beyond the source run cohort")
                cached: dict[str, dict[str, Fold]] = {i.id: {} for i in dataset.instances}
                with (source_run / "folds.jsonl").open() as stream:
                    for line in stream:
                        event = json.loads(line)
                        if event["instance_id"] in cached and event["kind"] == "mfe":
                            values = cached[event["instance_id"]]
                            prediction = Fold(event["structure"], event["energy"])
                            if (
                                event["sequence"] in values
                                and values[event["sequence"]] != prediction
                            ):
                                raise ValueError("Inconsistent historical predictions")
                            values[event["sequence"]] = prediction
                results = []
                with (
                    (run / "folds.jsonl").open("w", buffering=1) as trace,
                    (run / "results.jsonl").open("w", buffering=1) as result_stream,
                ):
                    for instance in dataset.instances:
                        start = time.perf_counter()
                        space = CompatibleSpace(instance, source_config["max_edits"])
                        total_pool = sum(
                            min(n, source_config["pool_size"]) for n in space.counts[1:]
                        )
                        oracle = Oracle(instance.id, "coverage", total_pool + 1, trace)
                        oracle.cache = dict(cached[instance.id])
                        damaged = oracle.get(instance.damaged, phase="coverage")
                        ranking = Ranking(instance, damaged, oracle)
                        shells = []
                        verification_folds = 0
                        for k in range(1, source_config["max_edits"] + 1):
                            rng = random.Random(f"{source_config['seed']}:pool:{instance.id}:{k}")
                            pool, pool_stats = propose(
                                space,
                                k,
                                source_config["pool_size"],
                                rng,
                                cast(ProposalPolicy, policy),
                                ranking.focus,
                            )
                            random_order = list(pool)
                            rng.shuffle(random_order)
                            orders = {
                                "random": random_order,
                                "local": sorted(
                                    pool,
                                    key=lambda es: (
                                        sum(min(abs(i - j) for j in ranking.focus) for i, _ in es),
                                        es,
                                    ),
                                ),
                                "energy": sorted(pool, key=ranking.energy),
                            }
                            successes = set()
                            for edits in pool:
                                if (
                                    oracle.get(
                                        mutate(instance.damaged, edits), phase="coverage"
                                    ).structure
                                    == instance.target
                                ):
                                    successes.add(edits)
                            witness = next((edits for edits in pool if edits in successes), None)
                            if witness is not None:
                                verifier = Oracle(instance.id, "coverage_verification", 1, trace)
                                verified = verifier.get(
                                    mutate(instance.damaged, witness), phase="verification"
                                )
                                if verified.structure != instance.target:
                                    raise RuntimeError("Pool witness verification failed")
                                verification_folds += 1
                            shells.append(
                                {
                                    "edits": k,
                                    "full_shell_count": space.counts[k],
                                    "pool_count": len(pool),
                                    "restoring_candidates": len(successes),
                                    "verified_witness": witness,
                                    "proposal_stats": asdict(pool_stats),
                                    "first_restoring_rank": {
                                        name: next(
                                            (
                                                i + 1
                                                for i, es in enumerate(order)
                                                if es in successes
                                            ),
                                            None,
                                        )
                                        for name, order in orders.items()
                                    },
                                }
                            )
                        any_repair = damaged.structure == instance.target or any(
                            s["restoring_candidates"] for s in shells
                        )
                        complete = all(s["pool_count"] == s["full_shell_count"] for s in shells)
                        result = {
                            "instance_id": instance.id,
                            "component": instance.component,
                            "shells": shells,
                            "already_target": damaged.structure == instance.target,
                            "pool_contains_repair": any_repair,
                            "full_space_enumerated": complete,
                            "status": "repair_in_pool"
                            if any_repair
                            else "proven_no_repair_within_budget"
                            if complete
                            else "no_repair_in_sampled_pool",
                            "fresh_mfe_calls": oracle.calls,
                            "reused_mfe_predictions": oracle.hits,
                            "energy_evaluations": oracle.energy_calls,
                            "verification_folds": verification_folds,
                            "wall_seconds": time.perf_counter() - start,
                        }
                        result_stream.write(json.dumps(result) + "\n")
                        result_stream.flush()
                        results.append(result)
                        logger.info(
                            "%s %s fresh_folds=%d", instance.id, result["status"], oracle.calls
                        )
                (run / "summary.json").write_text(
                    json.dumps(
                        {
                            "instances": len(results),
                            "pool_contains_repair": sum(r["pool_contains_repair"] for r in results),
                            "complete_negative_certificates": sum(
                                r["status"] == "proven_no_repair_within_budget" for r in results
                            ),
                            "sampled_pool_negatives": sum(
                                r["status"] == "no_repair_in_sampled_pool" for r in results
                            ),
                            "fresh_mfe_calls": sum(r["fresh_mfe_calls"] for r in results),
                            "reused_mfe_predictions": sum(
                                r["reused_mfe_predictions"] for r in results
                            ),
                            "verification_folds": sum(r["verification_folds"] for r in results),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                (run / "artifacts.sha256.json").write_text(
                    json.dumps(
                        {
                            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in run.iterdir()
                            if p.is_file() and p.name not in ("status.json", "console.log")
                        },
                        indent=2,
                    )
                    + "\n"
                )
                status.write_text(json.dumps({"status": "completed"}) + "\n")
            except BaseException as error:
                logger.exception("Coverage failed")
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
            finally:
                logger.removeHandler(file_handler)
                logger.removeHandler(handler)
                original_stderr.close()
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    main(
        args.source_run.resolve(),
        args.limit,
        args.dataset_manifest.resolve(),
        args.output.resolve(),
    )
