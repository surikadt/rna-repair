import argparse
import gzip
import json
import pickle
import shutil
import sys
import tarfile
import time
import traceback
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TypeAlias, cast
from uuid import uuid4

import RNA
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from rna_repair.core.candidate_pools import checksum, generate, load, save
from rna_repair.core.folding import fold
from rna_repair.core.heuristics import Method, Oracle, search
from rna_repair.core.problem import Instance, mutate
from rna_repair.evaluation.evaluation_data import (
    access_guard,
    damage,
    default_manifest,
    originals,
    select_cohort,
)
from rna_repair.legacy_checkpoints import install_legacy_checkpoint_aliases
from rna_repair.models.feedback_ranker import FeedbackOrder
from rna_repair.models.graph_ranker import GraphScorer, configure_cuda
from rna_repair.models.ranking_pilot import CandidateOrder
from rna_repair.source import project_source_files

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "runs/formal-protocol-v1-20261110T060714-28a8b213/registry.json"
METHODS = ("energy", "boosted", "mlp", "gnn_energy", "gnn", "feedback_static", "feedback")
Model: TypeAlias = HistGradientBoostingClassifier | Pipeline | GraphScorer


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_instances(path: Path) -> list[Instance]:
    return [
        Instance(
            r["id"],
            r["sequence_id"],
            r["component"],
            r["damaged"],
            r["target"],
            frozenset(r["frozen"]),
        )
        for r in json.loads(path.read_text())
    ]


def artifact_manifest(run: Path) -> dict[str, str]:
    return {
        str(p.relative_to(run)): checksum(p)
        for p in sorted(run.rglob("*"))
        if p.is_file() and p.name not in ("status.json", "console.log", "artifacts.sha256.json")
    }


def registry_spec(path: Path) -> dict[str, object]:
    spec = json.loads(path.read_text())
    if (
        spec["version"] != "formal-protocol-v1"
        or spec["model_refitting"] is not False
        or tuple(spec["methods"]) != METHODS
        or spec["budgets"] != [32, 128, 512]
        or spec["proposal_seeds"] != [20261013, 20261014, 20261015]
        or spec["pool_cap_per_shell"] != 4096
        or spec["feedback_refresh_failed_queries"] != 8
    ):
        raise ValueError("Registry differs from frozen protocol")
    for name, expected in spec["code_sha256"].items():
        if checksum(ROOT / name) != expected:
            raise ValueError(f"Frozen implementation changed: {name}")
    for method, entry in spec["methods"].items():
        source = Path(entry["source"])
        if checksum(source / "artifacts.sha256.json") != entry["source_artifact_manifest_sha256"]:
            raise ValueError("Changed checkpoint source manifest")
        if (
            entry["checkpoint"] is not None
            and checksum(Path(entry["checkpoint"])) != entry["checkpoint_sha256"]
        ):
            raise ValueError(f"Changed frozen checkpoint: {method}")
    return cast(dict[str, object], spec)


def models(run: Path) -> dict[str, Model]:
    config = json.loads((run / "config.json").read_text())
    install_legacy_checkpoint_aliases()
    result: dict[str, Model] = {}
    for method, entry in config["checkpoints"].items():
        if method == "energy":
            continue
        path = run / entry["path"]
        if checksum(path) != entry["sha256"]:
            raise ValueError("Checkpoint changed before inference")
        with path.open("rb") as stream:
            estimator = pickle.load(stream)
        if method in ("gnn", "gnn_energy"):
            if not isinstance(estimator, GraphScorer) or estimator.network.use_energy != (
                method == "gnn_energy"
            ):
                raise ValueError("Wrong graph checkpoint/ablation")
            estimator.network.eval()
        elif method == "mlp":
            if not isinstance(estimator, Pipeline):
                raise ValueError("Wrong MLP checkpoint")
        elif not isinstance(estimator, HistGradientBoostingClassifier):
            raise ValueError("Wrong boosted checkpoint")
        result[method] = estimator
    return result


def prepare(
    output: Path,
    reservation: str = "train",
    registry: Path = REGISTRY,
    manifest: Path | None = None,
    count: int = 8,
    replay: Path | None = None,
    initiation: Path | None = None,
    validation: Path | None = None,
    validation_audit: Path | None = None,
    methods: tuple[str, ...] = METHODS,
    shard_size: int = 50,
) -> Path:
    run = output / f"frozen-{reservation}-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    write(run / "status.json", {"status": "preparing"})
    (run / "console.log").write_text("Preparing checkpoint-only evaluation; no fitting path.\n")
    print(run, flush=True)
    try:
        access_guard(reservation, registry, initiation, validation, validation_audit)
        registry_spec(registry)
        spec = json.loads(registry.read_text())
        if (
            not methods
            or len(set(methods)) != len(methods)
            or any(m not in METHODS for m in methods)
        ):
            raise ValueError("Invalid or repeated methods")
        if shard_size < 1:
            raise ValueError("Shard size must be positive")
        manifest = manifest or default_manifest(reservation)
        if reservation != "train":
            if replay is not None or methods != METHODS or shard_size != 50:
                raise ValueError("Reserved evaluation cannot alter methods, replay or shards")
            count = spec["cohort_sizes"][reservation]
            if checksum(manifest) != spec["reserved_metadata"][reservation]["manifest_sha256"]:
                raise ValueError("Reserved manifest differs from registry")
        source = originals(
            manifest, reservation, registry, initiation, validation, validation_audit
        )
        if replay is not None:
            from rna_repair.evaluation.evaluation_results import verify_artifacts

            verify_artifacts(replay)
            old = read_instances(replay / "dev-instances.json")
            if not 1 <= count <= len(old):
                raise ValueError("Replay count exceeds source cohort")
            by_id = {r.sequence_id: r for r in source}
            selected = [by_id[i.sequence_id] for i in old[:count]]
        else:
            selected = select_cohort(source, reservation, count)
        shutil.copyfile(registry, run / "registry.json")
        shutil.copyfile(manifest, run / "dataset-manifest.json")
        if initiation is not None:
            shutil.copyfile(initiation, run / "initiation.json")
        # Selection is persisted before any original/damage fold, including failures.
        write(run / "selected-originals.json", [asdict(r) for r in selected])
        checkpoints = {}
        (run / "checkpoints").mkdir()
        for method in methods:
            entry = spec["methods"][method]
            relative = None
            if entry["checkpoint"] is not None:
                relative = f"checkpoints/{entry['checkpoint_sha256']}.pkl"
                if not (run / relative).exists():
                    shutil.copyfile(entry["checkpoint"], run / relative)
            checkpoints[method] = {"path": relative, "sha256": entry["checkpoint_sha256"]}
        files = project_source_files(ROOT)
        code = {str(p.relative_to(ROOT)): checksum(p) for p in files}
        config = {
            "version": "frozen-evaluation-v1",
            "reservation": reservation,
            "registry_sha256": checksum(registry),
            "manifest_sha256": checksum(manifest),
            "initiation_sha256": checksum(initiation) if initiation else None,
            "validation": str(validation.resolve()) if validation else None,
            "validation_audit": str(validation_audit.resolve()) if validation_audit else None,
            "replay": str(replay.resolve()) if replay else None,
            "selection": "fixed source prefix for train replay"
            if replay
            else "frozen outcome-blind hash",
            "methods": methods,
            "budgets": spec["budgets"],
            "proposal_seeds": spec["proposal_seeds"],
            "cap": 4096,
            "count": len(selected),
            "shard_size": shard_size,
            "checkpoints": checkpoints,
            "expected_records": len(selected) * len(methods) * 9,
            "threads": 2,
            "code_sha256": code,
            "fitting_calls": 0,
        }
        write(run / "config.json", config)
        write(
            run / "environment.json",
            {
                "python": sys.version,
                "command": sys.argv,
                "packages": {
                    n: version(n) for n in ("numpy", "scikit-learn", "torch", "ViennaRNA")
                },
            },
        )
        with tarfile.open(run / "source.tar.gz", "w:gz") as archive:
            for path in files:
                archive.add(path, arcname=str(path.relative_to(ROOT)))
        if RNA.__version__ != "2.7.2":
            raise ValueError("Pinned folding version required")
        instances = []
        with (run / "original-folds.jsonl").open("w", buffering=1) as trace:
            for original in selected:
                start = time.perf_counter()
                prediction = fold(original.sequence)
                trace.write(
                    json.dumps(
                        {
                            "sequence_id": original.sequence_id,
                            "sequence": original.sequence,
                            **asdict(prediction),
                            "phase": "original_validation_offline",
                            "fresh": True,
                            "fold_seconds": time.perf_counter() - start,
                        }
                    )
                    + "\n"
                )
                if prediction.structure != original.target:
                    raise ValueError(
                        "Original target changed; no filtering or replacement permitted"
                    )
                instances.append(damage(original))
        write(
            run / "instances.json", [{**asdict(i), "frozen": sorted(i.frozen)} for i in instances]
        )
        if replay is not None and instances != old[:count]:
            raise ValueError("Reconstructed replay damage differs")
        for i in instances:
            for seed in spec["proposal_seeds"]:
                directory = run / "pools" / f"{i.sequence_id}-{seed}"
                if replay is not None:
                    shutil.copytree(replay / "pools" / directory.name, directory)
                    load(directory, i, seed)
                else:
                    save(directory, generate(i, seed))
        write(
            run / "shards.json",
            [
                {
                    "index": j // shard_size,
                    "offset": j,
                    "ids": [i.id for i in instances[j : j + shard_size]],
                }
                for j in range(0, len(instances), shard_size)
            ],
        )
        write(run / "preparation.sha256.json", artifact_manifest(run))
        write(run / "status.json", {"status": "prepared"})
        return run
    except BaseException as error:
        (run / "error.log").write_text(traceback.format_exc())
        write(run / "status.json", {"status": "failed", "error": repr(error)})
        raise


def evaluate_shard(
    master: Path, shard: Path, ids: list[str], offset: int, estimators: Mapping[str, Model]
) -> None:
    check_access(master)
    config = json.loads((master / "config.json").read_text())
    instances = [i for i in read_instances(master / "instances.json") if i.id in ids]
    write(
        shard / "config.json",
        {
            "master_preparation_sha256": checksum(master / "preparation.sha256.json"),
            "ids": ids,
            "offset": offset,
        },
    )
    write(shard / "status.json", {"status": "running"})
    started = time.perf_counter()
    try:
        with (
            threadpool_limits(limits=2),
            (shard / "results.jsonl").open("w", buffering=1) as output,
        ):
            for index, i in enumerate(instances, offset):
                names = config["methods"]
                rotation = index % len(names)
                order = names[rotation:] + names[:rotation]
                for seed in config["proposal_seeds"]:
                    pools = load(master / "pools" / f"{i.sequence_id}-{seed}", i, seed)
                    for name in order:
                        method = cast(Method, name)
                        with (
                            gzip.open(
                                shard / f"folds-{i.sequence_id}-{seed}-{method}.jsonl.gz",
                                "wt",
                                compresslevel=1,
                            ) as trace,
                            gzip.open(
                                shard / f"scores-{i.sequence_id}-{seed}-{method}.jsonl.gz",
                                "wt",
                                compresslevel=1,
                            ) as scores,
                        ):
                            for budget in config["budgets"]:
                                estimator = estimators.get(name)
                                if isinstance(estimator, GraphScorer):
                                    estimator.cached_instance = None
                                    estimator.cached_context = None
                                ordering: CandidateOrder | FeedbackOrder
                                if name in ("feedback", "feedback_static"):
                                    if not isinstance(estimator, HistGradientBoostingClassifier):
                                        raise ValueError(
                                            "Feedback requires frozen boosted checkpoint"
                                        )
                                    ordering = FeedbackOrder(estimator, scores, name == "feedback")
                                else:
                                    ordering = CandidateOrder(estimator, scores)
                                result = search(
                                    i,
                                    method,
                                    budget,
                                    3,
                                    4096,
                                    seed,
                                    trace,
                                    pools=pools,
                                    order_candidates=ordering,
                                    observe_candidate=ordering.observe
                                    if isinstance(ordering, FeedbackOrder) and name == "feedback"
                                    else None,
                                    rerank_every=8 if name == "feedback" else 0,
                                )
                                start = time.perf_counter()
                                if result.repair is not None:
                                    edits = result.repair
                                    if (
                                        len(edits) > 3
                                        or len({p for p, _ in edits}) != len(edits)
                                        or any(p in i.frozen or i.damaged[p] == b for p, b in edits)
                                    ):
                                        raise ValueError("Invalid repair witness")
                                    verified = Oracle(i.id, name, budget, trace).get(
                                        mutate(i.damaged, edits), "verification"
                                    )
                                    if verified.structure != i.target:
                                        raise ValueError("Fresh witness verification failed")
                                verification_seconds = time.perf_counter() - start
                                output.write(
                                    json.dumps(
                                        {
                                            **asdict(result),
                                            "seed": seed,
                                            "cohort_index": index,
                                            "feature_seconds": ordering.feature_seconds,
                                            "inference_seconds": ordering.inference_seconds,
                                            "score_output_seconds": ordering.output_seconds,
                                            "shared_pool_generation_seconds": (
                                                pools.generation_seconds
                                            ),
                                            "verification_seconds": verification_seconds,
                                            "wall_with_pool_and_verification": result.wall_seconds
                                            + pools.generation_seconds
                                            + verification_seconds,
                                        }
                                    )
                                    + "\n"
                                )
                message = f"Evaluated {index + 1}/{config['count']} {i.id}"
                with (shard / "console.log").open("a") as log:
                    log.write(message + "\n")
                print(message, flush=True)
        from rna_repair.evaluation.evaluation_results import audit_shard

        write(shard / "audit.json", audit_shard(master, shard, estimators))
        write(shard / "artifacts.sha256.json", artifact_manifest(shard))
        write(
            shard / "status.json",
            {"status": "completed", "wall_seconds": time.perf_counter() - started},
        )
    except BaseException as error:
        (shard / "error.log").write_text(traceback.format_exc())
        write(shard / "status.json", {"status": "failed", "error": repr(error)})
        raise


def check_access(master: Path) -> None:
    config = json.loads((master / "config.json").read_text())
    access_guard(
        config["reservation"],
        master / "registry.json",
        master / "initiation.json" if config.get("initiation_sha256") else None,
        None,
    )


def execute(master: Path) -> None:
    from rna_repair.evaluation.evaluation_results import summarize, verify_artifacts

    check_access(master)
    status = json.loads((master / "status.json").read_text())["status"]
    if status not in ("prepared", "running", "failed", "interrupted"):
        raise ValueError(
            "Only prepared/incomplete masters may execute; completed runs are immutable"
        )
    for name, expected in json.loads((master / "preparation.sha256.json").read_text()).items():
        if checksum(master / name) != expected:
            raise ValueError("Prepared input or checkpoint changed")
    config = json.loads((master / "config.json").read_text())
    for name, expected in config["code_sha256"].items():
        if checksum(ROOT / name) != expected:
            raise ValueError("Evaluator changed since preparation")
    estimators = models(master)
    if any(isinstance(m, GraphScorer) for m in estimators.values()):
        configure_cuda(20261109)
    write(master / "status.json", {"status": "running"})
    try:
        selected_shards = []
        attempts_path = master / "attempts.jsonl"
        attempts = (
            [json.loads(s) for s in attempts_path.read_text().splitlines()]
            if attempts_path.exists()
            else []
        )
        with attempts_path.open("a", buffering=1) as journal:
            for plan in json.loads((master / "shards.json").read_text()):
                reusable = [
                    a
                    for a in attempts
                    if a["index"] == plan["index"]
                    and json.loads((master / a["path"] / "status.json").read_text())["status"]
                    == "completed"
                ]
                if len(reusable) > 1:
                    raise ValueError("Multiple completed attempts for one assigned shard")
                if reusable:
                    shard = master / reusable[0]["path"]
                    verify_artifacts(shard)
                    saved = json.loads((shard / "config.json").read_text())
                    if (
                        saved["ids"] != plan["ids"]
                        or saved["offset"] != plan["offset"]
                        or saved["master_preparation_sha256"]
                        != checksum(master / "preparation.sha256.json")
                    ):
                        raise ValueError("Shard reuse identity differs")
                else:
                    shard = master / "shards" / f"{plan['index']:03d}-{uuid4().hex[:8]}"
                    shard.mkdir(parents=True, exist_ok=False)
                    # A journal entry points only to an existing, status-bearing attempt.
                    write(shard / "status.json", {"status": "running"})
                    journal.write(
                        json.dumps({"index": plan["index"], "path": str(shard.relative_to(master))})
                        + "\n"
                    )
                    evaluate_shard(master, shard, plan["ids"], plan["offset"], estimators)
                selected_shards.append(str(shard.relative_to(master)))
        write(master / "completed-shards.json", selected_shards)
        records = [
            json.loads(s)
            for name in selected_shards
            for s in (master / name / "results.jsonl").read_text().splitlines()
        ]
        with (master / "results.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")
        write(master / "summary.json", summarize(master, records))
        write(
            master / "audit.json",
            {
                "passed": True,
                "records": len(records),
                "shards": len(selected_shards),
                "fresh_audit_mfe_calls": 0,
                "fitting_calls": 0,
            },
        )
        write(
            master / "device.json",
            {
                "graph_cuda": any(isinstance(m, GraphScorer) for m in estimators.values()),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            },
        )
        write(master / "artifacts.sha256.json", artifact_manifest(master))
        write(master / "status.json", {"status": "completed"})
        with (master / "console.log").open("a") as log:
            log.write(
                f"Completed {len(records)} records in {len(selected_shards)} shards; "
                "fitting calls=0.\n"
            )
        print(f"Completed {master}", flush=True)
    except BaseException as error:
        (master / f"error-{uuid4().hex[:8]}.log").write_text(traceback.format_exc())
        write(
            master / "status.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "error": repr(error),
            },
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--reservation", choices=("train", "validation", "test"), default="train")
    p.add_argument("--registry", type=Path, default=REGISTRY)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--replay", type=Path)
    p.add_argument("--initiation", type=Path)
    p.add_argument("--validation", type=Path)
    p.add_argument("--validation-audit", type=Path)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p = commands.add_parser("run")
    p.add_argument("master", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        execute(args.master.resolve())
    else:
        prepare(
            args.output.resolve(),
            args.reservation,
            args.registry.resolve(),
            count=args.count,
            replay=args.replay,
            initiation=args.initiation,
            validation=args.validation,
            validation_audit=args.validation_audit,
            methods=tuple(args.methods),
        )
