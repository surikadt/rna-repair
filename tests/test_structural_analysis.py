import io
import json
import random
from pathlib import Path

import numpy as np
import pytest

import rna_repair.analysis.structural_analysis as structural_analysis
from rna_repair.analysis.structural_analysis import (
    ParentDifference,
    fold_subsets,
    interactions,
    load_originals,
    paired_subgroups,
    witness_distance,
)
from rna_repair.core.candidate_pools import checksum
from rna_repair.core.folding import Fold
from rna_repair.core.problem import BASES, Instance, mutate


def test_union_interaction_and_third_order_are_different() -> None:
    target = "(....)"
    structures = [target] * 8
    structures[7] = "......"
    effect = interactions(target, structures)
    assert effect.pair_union_nonseparable
    assert effect.emergent_pair_changes == effect.third_order_pairs == 1
    assert effect.suppressed_pair_changes == effect.sum_single_bp_distances == 0
    structures[3] = "......"
    pairwise = interactions(target, structures)
    assert pairwise.pair_union_nonseparable
    assert pairwise.third_order_pairs == 0


def test_suppressed_changes_and_union_separability() -> None:
    target = "(....)"
    structures = ["......" if m & 1 else target for m in range(8)]
    separable = interactions(target, structures)
    assert not separable.pair_union_nonseparable
    assert separable.third_order_pairs == 0
    structures[7] = target
    suppressed = interactions(target, structures)
    assert suppressed.pair_union_nonseparable
    assert suppressed.suppressed_pair_changes == 1
    assert suppressed.joint_bp_distance == 0


def test_chain_distance_is_distinct_from_target_graph() -> None:
    instance = Instance("i", "s", "c", "A" * 30, "(" + "." * 28 + ")", frozenset({0, 1, 2}))
    distance = witness_distance(instance, ((29, "U"),))
    assert distance.maximum_nearest_chain == 27
    assert distance.maximum_nearest_graph == 1
    assert distance.chain_far and not distance.graph_far
    assert not witness_distance(instance, ()).chain_far
    with pytest.raises(ValueError, match="Invalid witness"):
        witness_distance(instance, ((0, "G"),))


def test_subsets_charge_all_eight_masks_and_preserve_damage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = Instance("i", "s", "c", "CCCAAAAA", "." * 8, frozenset({0, 1, 2}))
    calls = []

    def fake_fold(sequence: str) -> Fold:
        calls.append(sequence)
        return Fold("." * 8, -float(sequence.count("C")))

    monkeypatch.setattr(structural_analysis, "fold", fake_fold)
    output = io.StringIO()
    predictions = fold_subsets(instance, "A" * 8, Fold("." * 8, -3), output)
    events = [json.loads(s) for s in output.getvalue().splitlines()]
    assert len(predictions) == len(calls) == len(set(calls)) == 8
    assert [r["mask"] for r in events] == list(range(8))
    assert calls[0] == "A" * 8 and calls[7] == instance.damaged
    assert all(r["fresh"] and r["phase"] == "structural_offline" for r in events)
    with pytest.raises(ValueError, match="differ exactly"):
        fold_subsets(instance, instance.damaged, predictions[7], io.StringIO())


def test_fresh_subsets_reject_changed_recorded_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = Instance("i", "s", "c", "CCCAAAAA", "." * 8, frozenset({0, 1, 2}))
    monkeypatch.setattr(structural_analysis, "fold", lambda _: Fold("." * 8, 0.0))
    output = io.StringIO()
    with pytest.raises(ValueError, match="differ from pinned"):
        fold_subsets(instance, "A" * 8, Fold("." * 8, -3), output)
    assert len(output.getvalue().splitlines()) == 8


def test_reserved_manifest_rejected_before_source_read(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"reservation": "test", "sealed": True}))
    with pytest.raises(ValueError, match="train-only"):
        load_originals([], manifest)


def test_original_loader_guards_dev_assignment_and_pinned_draw(tmp_path: Path) -> None:
    original = "A" * 8
    rng = random.Random("20261013:A:m3:s")
    edits = tuple(
        sorted(
            (p, rng.choice([b for b in BASES if b != original[p]])) for p in rng.sample(range(8), 3)
        )
    )
    instance = Instance(
        "A:m3:s", "s", "c", mutate(original, edits), "." * 8, frozenset(p for p, _ in edits)
    )
    (tmp_path / "source.csv").write_text(
        "sequence_id,sequence,target_structure,source_component\ns,AAAAAAAA,........,sc\n"
    )
    (tmp_path / "components.csv").write_text("source_component,full_component,split\nsc,c,train\n")
    (tmp_path / "frozen.json").write_text(
        json.dumps({"protocol": "joint-uniform A", "frozen_mutations": 3, "seed": 20261013})
    )
    assignments = tmp_path / "internal_components.csv"
    assignments.write_text("component,subset\nc,dev\n")
    manifest = tmp_path / "manifest.json"
    spec = {"reservation": "train", "sealed": False}
    for name, filename in (
        ("source_pool", "source.csv"),
        ("component_map", "components.csv"),
        ("frozen_problem", "frozen.json"),
    ):
        spec[name] = {"path": filename, "sha256": checksum(tmp_path / filename)}
    manifest.write_text(json.dumps(spec))
    assert load_originals([instance], manifest) == {instance.id: original}
    assignments.write_text("component,subset\nc,fit\n")
    with pytest.raises(ValueError, match="dev only"):
        load_originals([instance], manifest)
    assignments.write_text("component,subset\nc,dev\n")
    (tmp_path / "source.csv").write_text("corrupted\n")
    with pytest.raises(ValueError, match="Changed train source"):
        load_originals([instance], manifest)


def test_component_bootstrap_weights_originals_and_detects_interaction() -> None:
    rows = [ParentDifference(f"a{i}", f"c{i}", False, 0.0) for i in range(10)]
    rows += [ParentDifference(f"b{i}", f"c{i}", True, 1.0) for i in range(10)]
    rows += [ParentDifference("extra", "c0", True, 0.0)]
    result = paired_subgroups(rows)
    assert np.isclose(result["true_minus_false_difference"], 10 / 11)
    interval = result["interaction_95_interval"]
    assert isinstance(interval, list) and 0 < interval[0] <= interval[1] <= 1
    assert result["valid_joint_bootstrap_replicates"] == 2000
    assert result == paired_subgroups(rows)
    with pytest.raises(ValueError, match="unique parent"):
        paired_subgroups([*rows, rows[0]])


def test_small_groups_withhold_intervals() -> None:
    rows = [ParentDifference(f"i{i}", f"c{i}", bool(i), 1 / 3) for i in range(20)]
    result = paired_subgroups(rows)
    assert result["interaction_95_interval"] is None
    groups = result["groups"]
    assert isinstance(groups, list)
    assert groups[0]["interval_withheld_for_small_group"]
    assert groups[0]["component_95_interval"] is None
    assert groups[1]["component_95_interval"] is not None
