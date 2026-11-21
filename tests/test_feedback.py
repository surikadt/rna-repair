import gzip
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from rna_repair.core.candidate_pools import generate
from rna_repair.core.folding import Fold
from rna_repair.core.heuristics import Method, Oracle, Ranking, search
from rna_repair.core.problem import Instance, mutate, pairs
from rna_repair.models.feedback_ranker import (
    FeedbackOrder,
    Observation,
    candidate_arrays,
    feedback_features,
)


class SmallScorer:
    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        score = 1 / (1 + np.exp(-(0.1 * x[:, 0] - 0.01 * x[:, 2] + 0.2 * x[:, 11])))
        return np.column_stack([1 - score, score])


def instance() -> Instance:
    return Instance(
        "feedback",
        "feedback",
        "fit",
        "G" + "A" * 18 + "C",
        "(" + "." * 18 + ")",
        frozenset({2, 3, 4}),
    )


def test_feedback_features_match_direct_sequence_and_structural_calculations() -> None:
    i = instance()
    candidates = [((0, "C"), (19, "G")), ((5, "C"),), ((5, "G"), (6, "C"))]
    previous = Observation(((5, "C"), (6, "G")), Fold("..((........))......", -2.5), 9)
    initial = Fold("." * len(i.damaged), -1.2)
    matrix = feedback_features(i, candidate_arrays(i, candidates), initial, previous)
    ranking = Ranking(i, previous.prediction, Oracle(i.id, "audit", 1, io.StringIO()))
    old_sequence = mutate(i.damaged, previous.edits)
    for row, edits in zip(matrix, candidates, strict=True):
        killed, covered, distance, _ = ranking.structural(edits)
        assert row.tolist() == [
            1,
            len(pairs(previous.prediction.structure) ^ pairs(i.target)),
            -130,
            len(set(edits) & set(previous.edits)),
            sum(a != b for a, b in zip(mutate(i.damaged, edits), old_sequence, strict=True)),
            -killed,
            -covered,
            distance,
        ]
    baseline = feedback_features(i, candidate_arrays(i, candidates), initial, None)
    assert not baseline[:, 0].any()
    assert baseline[:, 1].tolist() == [1, 1, 1]
    assert baseline[:, 4].tolist() == [2, 1, 2]
    renamed = replace(i, id="other", component="another")
    assert np.array_equal(
        matrix, feedback_features(renamed, candidate_arrays(renamed, candidates), initial, previous)
    )


def test_feedback_requires_real_charged_past_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    i = instance()
    monkeypatch.setattr("rna_repair.core.heuristics.fold", lambda s: Fold("." * len(s), -1.0))
    oracle = Oracle(i.id, "feedback", 32, io.StringIO())
    ranking = Ranking(i, oracle.get(i.damaged), oracle)
    candidates = list(generate(i, 17, 30).shells[0])
    order = FeedbackOrder(SmallScorer(), io.StringIO(), True)
    order(ranking, candidates)
    assert oracle.calls == 1
    with pytest.raises(ValueError, match="newly charged"):
        order.observe(candidates[0], Fold("." * len(i.damaged), -1.0))
    prediction = oracle.get(mutate(i.damaged, candidates[0]))
    order.observe(candidates[0], prediction)
    with pytest.raises(ValueError, match="newly charged"):
        order.observe(candidates[0], prediction)
    old_calls, old_energy = oracle.calls, oracle.energy_calls
    order(ranking, candidates[1:])
    assert oracle.calls == old_calls and oracle.energy_calls == old_energy
    another = Oracle(i.id, "feedback", 32, io.StringIO())
    with pytest.raises(ValueError, match="cross executions"):
        order(Ranking(i, another.get(i.damaged), another), candidates)


def test_static_and_adaptive_have_same_first_order_and_legal_refreshes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    i = instance()
    monkeypatch.setattr("rna_repair.core.heuristics.fold", lambda s: Fold("." * len(s), -1.0))
    records = {}
    for enabled in (False, True):
        method: Method = "feedback" if enabled else "feedback_static"
        trace, scores = io.StringIO(), io.StringIO()
        order = FeedbackOrder(SmallScorer(), scores, enabled)
        result = search(
            i,
            method,
            32,
            3,
            30,
            17,
            trace,
            pools=generate(i, 17, 30),
            order_candidates=order,
            observe_candidate=order.observe if enabled else None,
            rerank_every=8 if enabled else 0,
        )
        assert result.folds == 32
        records[enabled] = [json.loads(line) for line in scores.getvalue().splitlines()]
        if not enabled:
            assert all(
                frame["observations"] == 0 and not np.asarray(frame["features"])[:, 6].any()
                for frame in records[enabled]
            )
        else:
            assert records[enabled][1]["history_fold_index"] == 9
            assert records[enabled][1]["observations"] == 8
            assert len(records[enabled][1]["edits"]) == 22
            assert len(records[enabled]) > len(records[False])
    assert records[True][0]["order"] == records[False][0]["order"]
    assert records[True][0]["features"] == records[False][0]["features"]


def small_completed_feedback_run(tmp_path: "Path", monkeypatch: pytest.MonkeyPatch) -> "Path":
    import pickle
    from dataclasses import asdict

    from rna_repair.core.candidate_pools import checksum, save
    from rna_repair.models.ranking_pilot import CandidateOrder

    i = instance()
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr("rna_repair.core.heuristics.fold", lambda s: Fold("." * len(s), -1.0))
    model = SmallScorer()
    with (source / "model.pkl").open("wb") as f:
        pickle.dump(model, f)
    (source / "config.json").write_text(
        json.dumps(
            {
                "learner": "feedback",
                "methods": ["energy", "feedback_static", "feedback"],
                "cap": 30,
                "proposal_seeds": [17],
                "budgets": [32],
            }
        )
    )
    (source / "dev-instances.json").write_text(
        json.dumps([{**asdict(i), "frozen": sorted(i.frozen)}])
    )
    pools = generate(i, 17, 30)
    save(source / "pools/feedback-17", pools)
    records = []
    for method in ("energy", "feedback_static", "feedback"):
        with (
            gzip.open(source / f"folds-feedback-17-{method}.jsonl.gz", "wt") as trace,
            gzip.open(source / f"scores-feedback-17-{method}.jsonl.gz", "wt") as scores,
        ):
            order = (
                CandidateOrder(None, scores)
                if method == "energy"
                else FeedbackOrder(model, scores, method == "feedback")
            )
            result = search(
                i,
                method,
                32,
                3,
                30,
                17,
                trace,
                pools=pools,
                order_candidates=order,
                observe_candidate=order.observe
                if isinstance(order, FeedbackOrder) and method == "feedback"
                else None,
                rerank_every=8 if method == "feedback" else 0,
            )
            records.append({**asdict(result), "seed": 17})
    (source / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (source / "status.json").write_text(json.dumps({"status": "completed"}))
    (source / "artifacts.sha256.json").write_text(
        json.dumps(
            {
                str(p.relative_to(source)): checksum(p)
                for p in source.rglob("*")
                if p.is_file() and p.name not in ("status.json", "artifacts.sha256.json")
            }
        )
    )
    for split in ("validation", "test", "quarantine"):
        folder = tmp_path / "data/splits-v1" / split
        folder.mkdir(parents=True)
        for name in ("source.csv", "components.csv"):
            p = folder / name
            p.touch()
            p.chmod(0)
    return source


def test_feedback_trace_audit_and_future_observation_rejection(
    tmp_path: "Path", monkeypatch: pytest.MonkeyPatch
) -> None:
    from rna_repair.analysis.feedback_audit import audit
    from rna_repair.core.candidate_pools import checksum

    source = small_completed_feedback_run(tmp_path, monkeypatch)
    monkeypatch.setattr("rna_repair.analysis.feedback_audit.ROOT", tmp_path)
    checked = audit(source, tmp_path / "audits")
    assert json.loads((checked / "status.json").read_text())["status"] == "completed"
    path = source / "scores-feedback-17-feedback.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        frames = [json.loads(s) for s in stream]
    frames[0]["history_fold_index"] = 999
    with gzip.open(path, "wt") as stream:
        stream.write("".join(json.dumps(f) + "\n" for f in frames))
    manifest = json.loads((source / "artifacts.sha256.json").read_text())
    manifest[path.name] = checksum(path)
    (source / "artifacts.sha256.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="past charged"):
        audit(source, tmp_path / "audits")
