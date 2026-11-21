import gzip
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from rna_repair.core.candidate_pools import checksum
from rna_repair.core.folding import Fold
from rna_repair.core.heuristics import Oracle, Ranking
from rna_repair.core.problem import BASES, PAIRS, Edits, Instance, mutate, pairs
from rna_repair.core.supervision import load_examples
from rna_repair.models.ranking_features import FEATURE_NAMES, extract

FEEDBACK_NAMES = (
    "feedback_present",
    "feedback_bp_distance",
    "feedback_energy_delta_centi",
    "shared_edits",
    "distance_to_feedback_sequence",
    "feedback_killed_gained_pairs",
    "feedback_covered_lost_positions",
    "feedback_focus_distance",
)
ALL_FEATURES = (*FEATURE_NAMES, *FEEDBACK_NAMES)


@dataclass(frozen=True)
class Observation:
    edits: Edits
    prediction: Fold
    fold_index: int


@dataclass(frozen=True)
class CandidateArrays:
    positions: NDArray[np.int64]
    bases: NDArray[np.int64]
    sequences: NDArray[np.int64]
    sizes: NDArray[np.int64]


def candidate_arrays(instance: Instance, candidates: list[Edits]) -> CandidateArrays:
    positions = np.full((len(candidates), 3), -1, dtype=np.int64)
    bases = np.full_like(positions, -1)
    sequences = np.tile(
        np.asarray([BASES.index(b) for b in instance.damaged], dtype=np.int64), (len(candidates), 1)
    )
    for index, edits in enumerate(candidates):
        for j, (position, base) in enumerate(edits):
            positions[index, j] = position
            bases[index, j] = BASES.index(base)
            sequences[index, position] = BASES.index(base)
    return CandidateArrays(positions, bases, sequences, (positions >= 0).sum(1))


def feedback_features(
    instance: Instance,
    arrays: CandidateArrays,
    initial: Fold,
    observation: Observation | None,
) -> NDArray[np.float64]:
    result = np.zeros((len(arrays.positions), 8), dtype=np.float64)
    prediction = observation.prediction if observation is not None else initial
    previous_edits = observation.edits if observation is not None else ()
    target, observed = pairs(instance.target), pairs(prediction.structure)
    gained, lost = sorted(observed - target), target - observed
    prev_positions = np.asarray([i for i, _ in previous_edits], dtype=np.int64)
    prev_bases = np.asarray([BASES.index(b) for _, b in previous_edits], dtype=np.int64)
    same_position = (arrays.positions[:, :, None] == prev_positions) & (
        arrays.positions[:, :, None] >= 0
    )
    shared = (same_position & (arrays.bases[:, :, None] == prev_bases)).sum((1, 2))
    distance = arrays.sizes + len(previous_edits) - same_position.sum((1, 2)) - shared
    result[:, 0] = int(observation is not None)
    result[:, 1] = len(observed ^ target)
    result[:, 2] = round(100 * (prediction.energy - initial.energy))
    result[:, 3], result[:, 4] = shared, distance
    canonical = np.asarray([[a + b in PAIRS for b in BASES] for a in BASES], dtype=np.bool_)
    if gained:
        a, b = np.asarray(gained).T
        result[:, 5] = (~canonical[arrays.sequences[:, a], arrays.sequences[:, b]]).sum(1)
    lost_positions = {i for pair in lost for i in pair}
    partners = {i: j for a, b in target for i, j in ((a, b), (b, a))}
    focus = instance.frozen | {partners[i] for i in instance.frozen if i in partners}
    focus |= {i for pair in set(gained) | lost for i in pair}
    lost_mask = np.asarray([i in lost_positions for i in range(len(instance.damaged))])
    focus_distance = np.asarray(
        [min(abs(i - j) for j in focus) for i in range(len(instance.damaged))]
    )
    valid = arrays.positions >= 0
    sites = arrays.positions.clip(0)
    result[:, 6] = (lost_mask[sites] * valid).sum(1)
    result[:, 7] = (focus_distance[sites] * valid).sum(1)
    return result


class FeedbackOrder:
    def __init__(
        self, estimator: HistGradientBoostingClassifier, output: TextIO, enabled: bool
    ) -> None:
        self.estimator = estimator
        self.output = output
        self.enabled = enabled
        self.oracle: Oracle | None = None
        self.instance: Instance | None = None
        self.observation: Observation | None = None
        self.observations = 0
        self.shell = 0
        self.indices: dict[Edits, int] = {}
        self.static = np.empty((0, 6), dtype=np.float64)
        self.feature_seconds = 0.0
        self.inference_seconds = 0.0
        self.output_seconds = 0.0

    def observe(self, edits: Edits, prediction: Fold) -> None:
        if not self.enabled or self.oracle is None or self.instance is None:
            raise ValueError("Feedback is disabled or unbound")
        sequence = mutate(self.instance.damaged, edits)
        if (
            self.oracle.cache.get(sequence) != prediction
            or prediction.structure == self.instance.target
            or (self.observation is not None and self.oracle.calls <= self.observation.fold_index)
        ):
            raise ValueError("Feedback must be a newly charged failed candidate of this execution")
        self.observation = Observation(edits, prediction, self.oracle.calls)
        self.observations += 1

    def __call__(self, ranking: Ranking, candidates: list[Edits]) -> list[Edits]:
        start = time.perf_counter()
        if self.oracle is None:
            self.oracle, self.instance = ranking.oracle, ranking.instance
        elif self.oracle is not ranking.oracle:
            raise ValueError("Feedback state cannot cross executions")
        k = len(candidates[0])
        if k != self.shell:
            self.shell = k
            self.indices = {edits: index for index, edits in enumerate(candidates)}
            self.static = np.asarray(
                [extract(ranking, edits).values() for edits in candidates], dtype=np.float64
            )
        static = self.static[[self.indices[edits] for edits in candidates]]
        dynamic = feedback_features(
            ranking.instance,
            candidate_arrays(ranking.instance, candidates),
            ranking.damaged,
            self.observation,
        )
        matrix = np.column_stack([static, dynamic])
        self.feature_seconds += time.perf_counter() - start
        start = time.perf_counter()
        scores = cast(list[float], self.estimator.predict_proba(matrix)[:, 1].tolist())
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Invalid feedback scores")
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]))
        self.inference_seconds += time.perf_counter() - start
        start = time.perf_counter()
        latest = self.observation
        self.output.write(
            json.dumps(
                {
                    "instance_id": ranking.instance.id,
                    "method": ranking.oracle.method,
                    "budget": ranking.oracle.budget,
                    "shell": k,
                    "features": matrix.tolist(),
                    "edits": candidates,
                    "scores": scores,
                    "order": order,
                    "score_kind": "positive_probability",
                    "observations": self.observations,
                    "history_fold_index": latest.fold_index if latest else 0,
                    "latest_edits": latest.edits if latest else [],
                    "latest_structure": latest.prediction.structure if latest else "",
                    "latest_energy": latest.prediction.energy if latest else 0,
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        self.output.flush()
        self.output_seconds += time.perf_counter() - start
        return [candidates[i] for i in order]


def fit(run: Path) -> None:
    from rna_repair.models.ranking_pilot import write_json

    config = json.loads((run / "config.json").read_text())
    pilot = Path(config["pilot"])
    examples = list(load_examples(pilot, "fit"))
    instances = {e.instance.id: e.instance for e in examples}
    keys = {(e.instance.id, e.edits): i for i, e in enumerate(examples)}
    if len(keys) != len(examples):
        raise ValueError("Duplicate fitting candidates")
    with np.load(run / "fit-features.npz") as data:
        x, y = data["features"], data["labels"]
        if not np.array_equal(
            data["instance_ids"], [e.instance.id for e in examples]
        ) or not np.array_equal(y, [e.restores for e in examples]):
            raise ValueError("Fitting labels and features differ")
    plan = json.loads((pilot / "plan.json").read_text())
    job = next(j for j in plan["source_jobs"] if j["method"] == "energy" and j["seed"] == 20261013)
    source = Path(job["path"])
    if checksum(source / "artifacts.sha256.json") != job["artifact_manifest_sha256"]:
        raise ValueError("Historical source manifest changed")
    manifest = json.loads((source / "artifacts.sha256.json").read_text())
    for name in ("config.json", "folds.jsonl.gz"):
        if checksum(source / name) != manifest[name]:
            raise ValueError(f"Historical source changed: {name}")
    source_config = json.loads((source / "config.json").read_text())
    if (
        source_config["methods"] != ["energy"]
        or source_config["seed"] != 20261013
        or 512 not in source_config["budgets"]
    ):
        raise ValueError("Unsupported feedback history source")
    initial: dict[str, Fold] = {}
    with gzip.open(run / "fit-folds.jsonl.gz", "rt") as folds:
        for line in folds:
            if '"kind": "energy"' in line:
                continue
            event = json.loads(line)
            if event["kind"] == "mfe":
                initial[event["instance_id"]] = Fold(event["structure"], event["energy"])
    grouped: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        grouped.setdefault(example.instance.id, []).append(index)
    initial_features = np.zeros((len(y), 8), dtype=np.float64)
    for iid, indices in grouped.items():
        initial_features[indices] = feedback_features(
            instances[iid],
            candidate_arrays(instances[iid], [examples[index].edits for index in indices]),
            initial[iid],
            None,
        )
    seen_initial: set[str] = set()
    completed: set[str] = set()
    history: dict[str, Observation] = {}
    history_lines: dict[str, int] = {}
    extra: list[NDArray[np.float64]] = []
    labels: list[bool] = []
    started = time.perf_counter()
    with (
        gzip.open(source / "folds.jsonl.gz", "rt") as stream,
        gzip.open(run / "fit-history.jsonl.gz", "wt") as audit,
    ):
        for line_number, line in enumerate(stream, 1):
            if '"kind": "energy"' in line:
                continue
            event = json.loads(line)
            iid = event["instance_id"]
            if iid not in instances or event["budget"] != 512 or event["phase"] != "search":
                continue
            instance = instances[iid]
            if event["kind"] != "mfe" or event["method"] != "energy" or iid in completed:
                raise ValueError("Invalid source trajectory context")
            sequence = event["sequence"]
            prediction = Fold(event["structure"], event["energy"])
            if sequence == instance.damaged:
                if event["fold_index"] != 1 or event["cached"] or iid in seen_initial:
                    raise ValueError("History must start with cold damage")
                if initial[iid] != prediction:
                    raise ValueError("Reused and fresh initial MFE differ")
                seen_initial.add(iid)
                continue
            edits = tuple(
                (i, b)
                for i, (a, b) in enumerate(zip(instance.damaged, sequence, strict=True))
                if a != b
            )
            if iid not in seen_initial or event["cached"] or (iid, edits) not in keys:
                raise ValueError("Invalid training trajectory candidate")
            row = keys[iid, edits]
            restores = prediction.structure == instance.target
            if restores != bool(y[row]):
                raise ValueError("Trajectory and guarded candidate label disagree")
            previous = history.get(iid)
            if previous is not None:
                if previous.fold_index >= event["fold_index"] or history_lines[iid] >= line_number:
                    raise ValueError("Training feedback is not strictly in the past")
                dynamic = feedback_features(
                    instance, candidate_arrays(instance, [edits]), initial[iid], previous
                )[0]
                extra.append(np.concatenate([x[row], dynamic]))
                labels.append(restores)
                audit.write(
                    json.dumps(
                        {
                            "instance_id": iid,
                            "edits": edits,
                            "label": restores,
                            "candidate_line": line_number,
                            "history_line": history_lines[iid],
                            "candidate_fold_index": event["fold_index"],
                            "history_fold_index": previous.fold_index,
                            "history_edits": previous.edits,
                            "history_structure": previous.prediction.structure,
                            "history_energy": previous.prediction.energy,
                            "static_row": row,
                        }
                    )
                    + "\n"
                )
            if not restores:
                history[iid] = Observation(edits, prediction, event["fold_index"])
                history_lines[iid] = line_number
            else:
                completed.add(iid)
    if not extra:
        raise ValueError("No causal feedback fitting rows")
    matrix = np.vstack([np.column_stack([x, initial_features]), np.asarray(extra)])
    target = np.concatenate([y, np.asarray(labels)])
    positive = int(target.sum())
    weights = np.where(
        target, len(target) / (2 * positive), len(target) / (2 * (len(target) - positive))
    )
    np.savez_compressed(run / "feedback-fit.npz", features=matrix, labels=target)
    extraction_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with threadpool_limits(limits=2):
        estimator = HistGradientBoostingClassifier(**config["model"])
        estimator.fit(matrix, target, sample_weight=weights)
    with (run / "model.pkl").open("wb") as output:
        pickle.dump(estimator, output)
    write_json(
        run / "training.json",
        {
            "static_examples": len(y),
            "causal_history_examples": len(extra),
            "examples": len(target),
            "positive": positive,
            "negative": len(target) - positive,
            "positive_weight": len(target) / (2 * positive),
            "negative_weight": len(target) / (2 * (len(target) - positive)),
            "history_extraction_seconds": extraction_seconds,
            "fit_seconds": time.perf_counter() - started,
            "source_job": str(source),
            "source_manifest_sha256": job["artifact_manifest_sha256"],
            "source_trace_sha256": manifest["folds.jsonl.gz"],
            "source_budget": 512,
            "features": ALL_FEATURES,
            "parameters": estimator.get_params(),
            "model_sha256": checksum(run / "model.pkl"),
            "new_label_mfe_calls": 0,
        },
    )
