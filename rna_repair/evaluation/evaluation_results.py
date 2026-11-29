import argparse
import gzip
import json
import shutil
import sys
import traceback
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_limits

from rna_repair.analysis.structural_analysis import (
    ParentDifference,
    paired_subgroups,
    witness_distance,
)
from rna_repair.core.candidate_pools import checksum, load
from rna_repair.core.folding import Fold
from rna_repair.core.problem import PAIRS, Edits, mutate, pairs
from rna_repair.evaluation.frozen_evaluation import Model, check_access, models, read_instances
from rna_repair.models.feedback_ranker import Observation, candidate_arrays, feedback_features
from rna_repair.models.graph_ranker import GraphScorer
from rna_repair.models.ranking_features import EnergyFeatures


def verify_artifacts(run: Path) -> None:
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Expected completed source/artifacts")
    manifest = json.loads((run / "artifacts.sha256.json").read_text())
    for name, expected in manifest.items():
        if checksum(run / name) != expected:
            raise ValueError(f"Changed artifact: {run / name}")


def audit_shard(master: Path, shard: Path, estimators: Mapping[str, Model]) -> dict[str, object]:
    config = json.loads((master / "config.json").read_text())
    plan = json.loads((shard / "config.json").read_text())
    if plan["master_preparation_sha256"] != checksum(master / "preparation.sha256.json"):
        raise ValueError("Shard belongs to another preparation")
    instances = [i for i in read_instances(master / "instances.json") if i.id in plan["ids"]]
    rows = [json.loads(s) for s in (shard / "results.jsonl").read_text().splitlines()]
    lookup = {(r["instance_id"], r["seed"], r["method"], r["budget"]): r for r in rows}
    expected = {
        (i.id, s, m, b)
        for i in instances
        for s in config["proposal_seeds"]
        for m in config["methods"]
        for b in config["budgets"]
    }
    if len(lookup) != len(rows) or set(lookup) != expected:
        raise ValueError("Missing or duplicate shard records")
    totals: Counter[str] = Counter()
    predictions_checked: set[str] = set()
    with threadpool_limits(limits=2):
        for instance_index, i in enumerate(instances):
            charged_initial = None
            for seed in config["proposal_seeds"]:
                pools = load(master / "pools" / f"{i.sequence_id}-{seed}", i, seed)
                initial_controls = {}
                rotation = (plan["offset"] + instance_index) % len(config["methods"])
                order = config["methods"][rotation:] + config["methods"][:rotation]
                actual_order = [
                    r["method"]
                    for r in rows
                    if r["instance_id"] == i.id
                    and r["seed"] == seed
                    and r["budget"] == config["budgets"][0]
                ]
                if actual_order != order:
                    raise ValueError("Prespecified cyclic method order changed")
                for method in config["methods"]:
                    events: dict[int, list[dict[str, Any]]] = defaultdict(list)
                    frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
                    for kind, target in (("folds", events), ("scores", frames)):
                        with gzip.open(
                            shard / f"{kind}-{i.sequence_id}-{seed}-{method}.jsonl.gz", "rt"
                        ) as stream:
                            for line in stream:
                                e = json.loads(line)
                                if (
                                    e["instance_id"] != i.id
                                    or e["method"] != method
                                    or e["budget"] not in config["budgets"]
                                ):
                                    raise ValueError("Mixed trace context")
                                target[e["budget"]].append(e)
                    for budget in config["budgets"]:
                        row = lookup[i.id, seed, method, budget]
                        if (
                            row["component"] != i.component
                            or row["cohort_index"] != plan["offset"] + instance_index
                            or row["compatible_counts"] != list(pools.counts)
                        ):
                            raise ValueError("Result context or candidate counts differ")
                        counts: Counter[str] = Counter()
                        mfe: dict[str, tuple[str, float]] = {}
                        energies: dict[tuple[str, str], float] = {}
                        queries = []
                        witnesses = []
                        for e in events[budget]:
                            sequence = e["sequence"]
                            if (
                                len(sequence) != len(i.damaged)
                                or any(sequence[p] != i.damaged[p] for p in i.frozen)
                                or sum(a != b for a, b in zip(sequence, i.damaged, strict=True)) > 3
                            ):
                                raise ValueError("Frozen positions/edit limit violated")
                            if e["phase"] == "verification":
                                if (
                                    e["kind"] != "mfe"
                                    or e["cached"]
                                    or e["fold_index"] != 1
                                    or e["energy_index"] != 0
                                ):
                                    raise ValueError("Verification must be fresh MFE")
                                witnesses.append(e)
                                continue
                            if e["kind"] == "mfe":
                                if e["phase"] != "search":
                                    raise ValueError("Unexpected MFE phase")
                                answer = e["structure"], e["energy"]
                                if e["cached"] != (sequence in mfe) or (
                                    e["cached"] and mfe[sequence] != answer
                                ):
                                    raise ValueError("MFE cache/cold accounting mismatch")
                                mfe[sequence] = answer
                                queries.append(e)
                                counts["cache_hits" if e["cached"] else "folds"] += 1
                            elif e["kind"] == "energy":
                                if e["phase"] != "scoring":
                                    raise ValueError("Unexpected energy phase")
                                key = sequence, e["structure"]
                                if e["cached"] != (key in energies) or (
                                    e["cached"] and energies[key] != e["energy"]
                                ):
                                    raise ValueError("Energy cache was not cold")
                                energies[key] = e["energy"]
                                counts[
                                    "energy_cache_hits" if e["cached"] else "energy_evaluations"
                                ] += 1
                            else:
                                raise ValueError("Unknown oracle event")
                            if (
                                e["fold_index"] != counts["folds"]
                                or e["energy_index"] != counts["energy_evaluations"]
                            ):
                                raise ValueError("Oracle indices disagree with charged calls")
                        if (
                            not queries
                            or queries[0]["sequence"] != i.damaged
                            or queries[0]["cached"]
                        ):
                            raise ValueError("Initial damaged fold must be charged")
                        initial_answer = queries[0]["structure"], queries[0]["energy"]
                        if charged_initial is not None and initial_answer != charged_initial:
                            raise ValueError("Methods/budgets disagree on initial fold")
                        charged_initial = initial_answer
                        if (
                            any(
                                counts[n] != row[n]
                                for n in (
                                    "folds",
                                    "cache_hits",
                                    "energy_evaluations",
                                    "energy_cache_hits",
                                )
                            )
                            or not 1 <= counts["folds"] <= budget
                            or len(witnesses) != int(row["success"])
                        ):
                            raise ValueError("Result/trace accounting mismatch")
                        if method == "gnn" and counts["energy_evaluations"] != 0:
                            raise ValueError("Thermodynamic ablation queried energies")
                        if row["success"]:
                            witness_edits = tuple((p, b) for p, b in row["repair"])
                            if (
                                len(witness_edits) > 3
                                or len({p for p, _ in witness_edits}) != len(witness_edits)
                                or tuple(sorted(witness_edits)) != witness_edits
                                or any(p in i.frozen or b == i.damaged[p] for p, b in witness_edits)
                                or witnesses[0]["sequence"] != mutate(i.damaged, witness_edits)
                                or witnesses[0]["sequence"] != queries[-1]["sequence"]
                                or witnesses[0]["structure"] != i.target
                                or witnesses[0]["energy"] != queries[-1]["energy"]
                            ):
                                raise ValueError("Invalid/unverified published witness")
                        elif row["repair"] is not None:
                            raise ValueError("Failure has a repair")
                        calls, frame_index = 1, 0
                        finished = queries[0]["structure"] == i.target
                        active = [k for k in (1, 2, 3) if pools.counts[k]]
                        initial_pairs, target_pairs = (
                            pairs(queries[0]["structure"]),
                            pairs(i.target),
                        )
                        gained, lost = initial_pairs - target_pairs, target_pairs - initial_pairs
                        lost_positions = {p for pair in lost for p in pair}
                        partners = {p: q for a, b in target_pairs for p, q in ((a, b), (b, a))}
                        focus = (
                            i.frozen
                            | {partners[p] for p in i.frozen if p in partners}
                            | {p for pair in gained | lost for p in pair}
                        )
                        expected_static: dict[Edits, list[int]] = {}
                        for shell_index, k in enumerate(active):
                            if finished or calls >= budget:
                                break
                            remaining = list(pools.shells[k - 1])
                            quota = max(1, (budget - calls) // (len(active) - shell_index))
                            before = calls
                            static: dict[Edits, list[float]] = {}
                            while (
                                remaining
                                and calls < budget
                                and calls - before < quota
                                and not finished
                            ):
                                if frame_index >= len(frames[budget]):
                                    raise ValueError("Missing score frame")
                                f = frames[budget][frame_index]
                                frame_index += 1
                                edits = [tuple((p, b) for p, b in es) for es in f["edits"]]
                                if edits != remaining or f["shell"] != k:
                                    raise ValueError("Scoring outside untested shell remainder")
                                numeric = np.asarray(f["features"], dtype=np.float64)
                                dynamic_method = method in ("feedback", "feedback_static")
                                schema = {
                                    "instance_id",
                                    "method",
                                    "budget",
                                    "shell",
                                    "features",
                                    "edits",
                                    "scores",
                                    "order",
                                    "score_kind",
                                }
                                if dynamic_method:
                                    schema |= {
                                        "observations",
                                        "history_fold_index",
                                        "latest_edits",
                                        "latest_structure",
                                        "latest_energy",
                                    }
                                if set(f) != schema:
                                    raise ValueError("Unexpected scoring inputs/schema")
                                if (
                                    numeric.shape != (len(edits), 14 if dynamic_method else 6)
                                    or not np.isfinite(numeric).all()
                                ):
                                    raise ValueError("Invalid saved feature matrix")
                                for es, values in zip(edits, numeric[:, :6], strict=True):
                                    if es not in expected_static:
                                        sequence = mutate(i.damaged, es)
                                        killed = sum(
                                            sequence[a] + sequence[b] not in PAIRS
                                            for a, b in gained
                                        )
                                        target_energy = (
                                            0
                                            if method == "gnn"
                                            else round(100 * energies[sequence, i.target])
                                        )
                                        gap_valid = int(killed == 0) if method != "gnn" else 0
                                        gap = (
                                            target_energy
                                            - round(
                                                100 * energies[sequence, queries[0]["structure"]]
                                            )
                                            if gap_valid
                                            else 0
                                        )
                                        expected_static[es] = [
                                            killed,
                                            sum(p in lost_positions for p, _ in es),
                                            sum(min(abs(p - q) for q in focus) for p, _ in es),
                                            target_energy,
                                            gap,
                                            gap_valid,
                                        ]
                                    if not np.array_equal(values, expected_static[es]):
                                        raise ValueError(
                                            "Static features differ from charged inputs"
                                        )
                                if dynamic_method:
                                    observation = None
                                    if method == "feedback" and calls > 1:
                                        previous = queries[calls - 1]
                                        previous_edits = tuple(
                                            (p, b)
                                            for p, (a, b) in enumerate(
                                                zip(i.damaged, previous["sequence"], strict=True)
                                            )
                                            if a != b
                                        )
                                        if previous["structure"] == i.target:
                                            raise ValueError("Feedback continued after success")
                                        observation = Observation(
                                            previous_edits,
                                            Fold(previous["structure"], previous["energy"]),
                                            calls,
                                        )
                                    if (
                                        f["history_fold_index"] != (calls if observation else 0)
                                        or f["observations"] != (calls - 1 if observation else 0)
                                        or f["latest_edits"]
                                        != (
                                            [list(es) for es in observation.edits]
                                            if observation
                                            else []
                                        )
                                        or f["latest_structure"]
                                        != (observation.prediction.structure if observation else "")
                                        or f["latest_energy"]
                                        != (observation.prediction.energy if observation else 0)
                                    ):
                                        raise ValueError(
                                            "History is not the latest past charged failure"
                                        )
                                    expected_context = feedback_features(
                                        i,
                                        candidate_arrays(i, edits),
                                        Fold(queries[0]["structure"], queries[0]["energy"]),
                                        observation,
                                    )
                                    if not np.array_equal(numeric[:, 6:], expected_context):
                                        raise ValueError(
                                            "Feedback features differ from available history"
                                        )
                                    for es, value in zip(edits, f["features"], strict=True):
                                        if es in static and static[es] != value[:6]:
                                            raise ValueError(
                                                "Static features changed across updates"
                                            )
                                        static[es] = value[:6]
                                    if frame_index == 1:
                                        initial_controls[method, budget] = (
                                            f["features"],
                                            f["scores"],
                                            f["order"],
                                        )
                                if method == "energy":
                                    expected_order = sorted(
                                        range(len(edits)),
                                        key=lambda j: EnergyFeatures(*f["features"][j]).energy_key(
                                            edits[j]
                                        ),
                                    )
                                    if f["scores"] or f["score_kind"] != "energy_key":
                                        raise ValueError("Invalid Energy scores")
                                else:
                                    if (
                                        len(f["scores"]) != len(edits)
                                        or not np.isfinite(f["scores"]).all()
                                        or f["score_kind"] != "positive_probability"
                                    ):
                                        raise ValueError("Invalid model probabilities")
                                    if method == "gnn" and not np.all(numeric[:, 3:] == 0):
                                        raise ValueError("Ablated energy features are nonzero")
                                    expected_order = sorted(
                                        range(len(edits)), key=lambda j: (-f["scores"][j], edits[j])
                                    )
                                    if method not in predictions_checked:
                                        estimator = estimators[method]
                                        predicted = (
                                            estimator.score(i, edits, numeric)
                                            if isinstance(estimator, GraphScorer)
                                            else estimator.predict_proba(numeric)[:, 1]
                                        )
                                        if not np.allclose(
                                            predicted, f["scores"], rtol=1e-7, atol=1e-9
                                        ):
                                            raise ValueError(
                                                "Scores differ from the frozen checkpoint"
                                            )
                                        predictions_checked.add(method)
                                if f["order"] != expected_order:
                                    raise ValueError("Score ordering mismatch")
                                ordered = [edits[j] for j in expected_order]
                                batch = min(
                                    len(ordered),
                                    budget - calls,
                                    quota - (calls - before),
                                    8 if method == "feedback" else budget,
                                )
                                consumed = 0
                                for es in ordered[:batch]:
                                    if (
                                        calls >= len(queries)
                                        or queries[calls]["sequence"] != mutate(i.damaged, es)
                                        or queries[calls]["cached"]
                                    ):
                                        raise ValueError(
                                            "Query differs from ranked untested candidate"
                                        )
                                    finished = queries[calls]["structure"] == i.target
                                    calls += 1
                                    consumed += 1
                                    if finished:
                                        break
                                remaining = ordered[consumed:]
                                totals["score_frames"] += 1
                        if (
                            calls != len(queries)
                            or frame_index != len(frames[budget])
                            or finished != row["success"]
                            or row["disruptive"] != (queries[0]["structure"] != i.target)
                        ):
                            raise ValueError("Unexplained query/frame or incorrect outcome")
                        expected_stop = (
                            "witness"
                            if finished
                            else "no_compatible_candidate_within_edit_budget"
                            if not active
                            else "fold_budget"
                            if calls >= budget
                            else "candidate_pool_exhausted"
                        )
                        if row["stop_reason"] != expected_stop:
                            raise ValueError("Incorrect stop/censor reason")
                        totals.update(counts)
                        totals["verification_folds"] += len(witnesses)
                if "feedback" in config["methods"] and "feedback_static" in config["methods"]:
                    for budget in config["budgets"]:
                        if initial_controls.get(("feedback", budget)) != initial_controls.get(
                            ("feedback_static", budget)
                        ):
                            raise ValueError("Initial adaptive/static control scores differ")
    return {
        "passed": True,
        "records": len(rows),
        "totals": dict(totals),
        "prediction_methods_checked": sorted(predictions_checked),
        "fresh_audit_mfe_calls": 0,
    }


def summarize(master: Path, rows: list[dict[str, Any]]) -> dict[str, object]:
    config = json.loads((master / "config.json").read_text())
    instances = read_instances(master / "instances.json")
    by_id = {i.id: i for i in instances}
    nonobstructed_ids = {
        i.id
        for i in instances
        if not any(
            a in i.frozen and b in i.frozen and i.damaged[a] + i.damaged[b] not in PAIRS
            for a, b in pairs(i.target)
        )
    }
    expected = {
        (i.id, s, m, b)
        for i in instances
        for s in config["proposal_seeds"]
        for m in config["methods"]
        for b in config["budgets"]
    }
    lookup = {(r["instance_id"], r["seed"], r["method"], r["budget"]): r for r in rows}
    if len(rows) != len(expected) or set(lookup) != expected:
        raise ValueError("Only a complete assigned cohort may be summarized")
    counts = []
    for method in config["methods"]:
        for budget in config["budgets"]:
            selected = [r for r in rows if r["method"] == method and r["budget"] == budget]
            disruptive = [r for r in selected if r["disruptive"]]
            nonobstructed = [r for r in disruptive if r["instance_id"] in nonobstructed_ids]
            distances = [
                witness_distance(by_id[r["instance_id"]], tuple((p, b) for p, b in r["repair"]))
                for r in disruptive
                if r["success"]
            ]
            counts.append(
                {
                    "method": method,
                    "budget": budget,
                    "raw_records": len(selected),
                    "raw_success": sum(r["success"] for r in selected),
                    "disruptive_records": len(disruptive),
                    "disruptive_success": sum(r["success"] for r in disruptive),
                    "nonobstructed_disruptive_records": len(nonobstructed),
                    "nonobstructed_disruptive_success": sum(r["success"] for r in nonobstructed),
                    "successful_witness_chain_far": sum(d.chain_far for d in distances),
                    "successful_witness_graph_far": sum(d.graph_far for d in distances),
                    "search_mfe_calls": sum(r["folds"] for r in selected),
                    "verification_mfe_calls": sum(r["success"] for r in selected),
                    "energy_evaluations": sum(r["energy_evaluations"] for r in selected),
                    "mean_actual_mfe_calls": float(np.mean([r["folds"] for r in disruptive]))
                    if disruptive
                    else None,
                    "successful_edit_counts": {
                        str(k): value
                        for k, value in Counter(
                            len(r["repair"]) for r in disruptive if r["success"]
                        ).items()
                    },
                    "timing_means": {
                        name: float(np.mean([r[name] for r in disruptive])) if disruptive else None
                        for name in (
                            "wall_with_pool_and_verification",
                            "feature_seconds",
                            "inference_seconds",
                            "score_output_seconds",
                            "energy_seconds",
                            "fold_seconds",
                            "verification_seconds",
                        )
                    },
                    "stop_reasons": dict(Counter(r["stop_reason"] for r in disruptive)),
                    "mean_success_fold_or_budget": float(
                        np.mean([r["folds"] if r["success"] else budget for r in disruptive])
                    )
                    if disruptive
                    else None,
                }
            )
    parents = [
        i
        for i in instances
        if lookup[i.id, config["proposal_seeds"][0], config["methods"][0], config["budgets"][0]][
            "disruptive"
        ]
    ]
    components = sorted({i.component for i in parents})
    comparisons = []
    if components:
        index = {c: j for j, c in enumerate(components)}
        draws = np.random.default_rng(20261110).integers(
            0, len(components), (10000, len(components))
        )
        sizes = np.bincount([index[i.component] for i in parents], minlength=len(components))
        for method in config["methods"]:
            if method == "energy":
                continue
            references = [
                r
                for r in ("energy", "feedback_static")
                if r in config["methods"]
                and r != method
                and (r == "energy" or method == "feedback")
            ]
            for reference in references:
                for budget in config["budgets"]:
                    differences = np.zeros(len(components))
                    left_wall = np.zeros(len(components))
                    right_wall = np.zeros(len(components))
                    for i in parents:
                        left = [lookup[i.id, s, method, budget] for s in config["proposal_seeds"]]
                        right = [
                            lookup[i.id, s, reference, budget] for s in config["proposal_seeds"]
                        ]
                        j = index[i.component]
                        differences[j] += np.mean(
                            [
                                float(a["success"]) - float(b["success"])
                                for a, b in zip(left, right, strict=True)
                            ]
                        )
                        left_wall[j] += np.mean(
                            [a["wall_with_pool_and_verification"] for a in left]
                        )
                        right_wall[j] += np.mean(
                            [b["wall_with_pool_and_verification"] for b in right]
                        )
                    bootstrap = differences[draws].sum(1) / sizes[draws].sum(1)
                    ratios = left_wall[draws].sum(1) / right_wall[draws].sum(1)
                    comparisons.append(
                        {
                            "method": method,
                            "reference": reference,
                            "budget": budget,
                            "difference": float(differences.sum() / sizes.sum()),
                            "nominal_95_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                            "adjusted_98_75_interval": np.quantile(
                                bootstrap, [0.00625, 0.99375]
                            ).tolist()
                            if method == "feedback" and budget in (32, 128)
                            else None,
                            "mean_wall_ratio": float(left_wall.sum() / right_wall.sum()),
                            "wall_ratio_95_interval": np.quantile(ratios, [0.025, 0.975]).tolist(),
                        }
                    )
    primary = [c for c in comparisons if c["method"] == "feedback" and c["budget"] in (32, 128)]
    wall_primary = [c for c in primary if c["reference"] == "energy"]
    structural = []
    shard_file = master / "completed-shards.json"
    if shard_file.exists():
        shard_by_id = {
            iid: master / name
            for name in json.loads(shard_file.read_text())
            for iid in json.loads((master / name / "config.json").read_text())["ids"]
        }
        factors = {}
        for i in parents:
            first_seed, first_method = config["proposal_seeds"][0], config["methods"][0]
            name = f"folds-{i.sequence_id}-{first_seed}-{first_method}.jsonl.gz"
            with gzip.open(shard_by_id[i.id] / name, "rt") as stream:
                initial = json.loads(next(stream))
            target_pairs = pairs(i.target)
            factors[i.id] = {
                "length_gt_100": len(i.damaged) > 100,
                "damage_touches_target_pair": any(
                    p in i.frozen for pair in target_pairs for p in pair
                ),
                "initial_bp_distance_gt_10": len(pairs(initial["structure"]) ^ target_pairs) > 10,
            }
        if "feedback" in config["methods"]:
            for factor in (
                "length_gt_100",
                "damage_touches_target_pair",
                "initial_bp_distance_gt_10",
            ):
                for reference in ("energy", "feedback_static"):
                    if reference not in config["methods"]:
                        continue
                    for budget in config["budgets"]:
                        subgroup_differences = [
                            ParentDifference(
                                i.id,
                                i.component,
                                factors[i.id][factor],
                                float(
                                    np.mean(
                                        [
                                            int(lookup[i.id, s, "feedback", budget]["success"])
                                            - int(lookup[i.id, s, reference, budget]["success"])
                                            for s in config["proposal_seeds"]
                                        ]
                                    )
                                ),
                            )
                            for i in parents
                        ]
                        if subgroup_differences:
                            structural.append(
                                {
                                    "factor": factor,
                                    "budget": budget,
                                    "reference": reference,
                                    **paired_subgroups(subgroup_differences),
                                }
                            )
    elif config["reservation"] != "train":
        raise ValueError("Reserved summary requires assigned shard traces")
    return {
        "reservation": config["reservation"],
        "parents": len(instances),
        "disruptive_parents": len(parents),
        "components": len(components),
        "counts": counts,
        "comparisons": comparisons,
        "exploratory_structural_subgroups": structural,
        "confirmatory": config["reservation"] == "test",
        "all_four_adjusted_lower_bounds_positive": len(primary) == 4
        and all(c["adjusted_98_75_interval"][0] > 0 for c in primary),
        "both_primary_mean_wall_ratios_at_most_1_25": len(wall_primary) == 2
        and all(c["mean_wall_ratio"] <= 1.25 for c in wall_primary),
        "warning": (
            "train/validation are descriptive; test confirmatory only under recorded "
            "initiation; seed replicates are not independent originals"
        ),
    }


def audit_master(master: Path) -> dict[str, object]:
    check_access(master)
    verify_artifacts(master)
    estimators = models(master)
    config = json.loads((master / "config.json").read_text())
    for name, expected in config["code_sha256"].items():
        if checksum(Path(__file__).resolve().parents[2] / name) != expected:
            raise ValueError("Audit/scoring code differs from prepared source")
    selected = json.loads((master / "selected-originals.json").read_text())
    original_folds = [
        json.loads(s) for s in (master / "original-folds.jsonl").read_text().splitlines()
    ]
    from rna_repair.evaluation.evaluation_data import SelectedOriginal, damage

    if len(original_folds) != len(selected) or len(selected) != config["count"]:
        raise ValueError("Offline original validation count differs")
    for original, event, instance in zip(
        selected, original_folds, read_instances(master / "instances.json"), strict=True
    ):
        if (
            event["sequence_id"] != original["sequence_id"]
            or event["sequence"] != original["sequence"]
            or event["structure"] != original["target"]
            or event["fresh"] is not True
            or event["phase"] != "original_validation_offline"
            or damage(SelectedOriginal(**original)) != instance
        ):
            raise ValueError("Offline source/target validation or damage draw differs")
    results = []
    for name in json.loads((master / "completed-shards.json").read_text()):
        shard = master / name
        verify_artifacts(shard)
        results.append(audit_shard(master, shard, estimators))
    rows = [json.loads(s) for s in (master / "results.jsonl").read_text().splitlines()]
    merged = [
        json.loads(s)
        for name in json.loads((master / "completed-shards.json").read_text())
        for s in (master / name / "results.jsonl").read_text().splitlines()
    ]
    if merged != rows:
        raise ValueError("Master result merge differs from selected shard records")
    # Wall-time bootstrap and count summaries must be reproducible too.
    if summarize(master, rows) != json.loads((master / "summary.json").read_text()):
        raise ValueError("Aggregate summary is not reproducible")
    return {"passed": True, "records": len(rows), "shards": results, "fresh_audit_mfe_calls": 0}


def saved_audit(master: Path, output: Path) -> Path:
    check_access(master)
    destination = output / f"evaluation-audit-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    destination.mkdir(parents=True, exist_ok=False)
    print(destination, flush=True)
    shutil.copyfile(__file__, destination / "audit.py")
    (destination / "config.json").write_text(
        json.dumps(
            {
                "source": str(master),
                "source_manifest_sha256": checksum(master / "artifacts.sha256.json"),
                "python": sys.version,
                "fresh_audit_mfe_calls": 0,
            },
            indent=2,
        )
        + "\n"
    )
    (destination / "status.json").write_text(json.dumps({"status": "running"}) + "\n")
    try:
        checked = audit_master(master)
        config = json.loads((master / "config.json").read_text())
        if config["replay"]:
            from rna_repair.evaluation.evaluation_replay import check_replay

            checked["replay"] = check_replay(master)
        (destination / "checks.json").write_text(json.dumps(checked, indent=2) + "\n")
        (destination / "console.log").write_text(
            "Verified source artifacts, cold budgets, score inputs/order, histories, "
            "witnesses, merge, bootstrap statistics and replay when specified.\n"
        )
        (destination / "artifacts.sha256.json").write_text(
            json.dumps(
                {
                    p.name: checksum(p)
                    for p in destination.iterdir()
                    if p.name not in ("status.json", "artifacts.sha256.json")
                },
                indent=2,
            )
            + "\n"
        )
        (destination / "status.json").write_text(json.dumps({"status": "completed"}) + "\n")
        return destination
    except BaseException as error:
        (destination / "error.log").write_text(traceback.format_exc())
        (destination / "status.json").write_text(
            json.dumps({"status": "failed", "error": repr(error)}) + "\n"
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("master", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "runs")
    args = parser.parse_args()
    saved_audit(args.master.resolve(), args.output.resolve())
