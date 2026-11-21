import io
import itertools
import json
import random
from dataclasses import replace

import pytest

from rna_repair.core.candidates import CompatibleSpace
from rna_repair.core.folding import Fold, fold
from rna_repair.core.heuristics import METHODS, Method, Oracle, Ranking, search
from rna_repair.core.problem import BASES, PAIRS, Instance, mutate, pairs


def test_compatible_space_matches_full_neighborhood() -> None:
    instance = Instance("small", "small", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    space = CompatibleSpace(instance, 3)
    for k in range(4):
        expected = set()
        for positions in itertools.combinations([0, 4, 5, 6], k):
            options = [[b for b in BASES if b != instance.damaged[i]] for i in positions]
            for bases in itertools.product(*options):
                edits = tuple(zip(positions, bases, strict=True))
                candidate = mutate(instance.damaged, edits)
                if candidate[0] + candidate[6] in PAIRS:
                    expected.add(edits)
        enumerated = list(space.enumerate(k))
        indexed = [space.at(k, rank) for rank in range(space.counts[k])]
        assert len(enumerated) == space.counts[k]
        assert set(enumerated) == expected
        assert indexed == enumerated
        pool = space.pool(k, 5, random.Random(17))
        assert len(pool) == min(5, space.counts[k])
        assert len(set(pool)) == len(pool)
        assert set(pool) <= expected


def test_frozen_incompatible_pair_has_no_candidates() -> None:
    instance = Instance("blocked", "blocked", "train", "AAAAAAA", "(.....)", frozenset({0, 1, 6}))
    assert CompatibleSpace(instance, 3).counts == [0, 0, 0, 0]


def test_coordinated_pair_edits_are_included() -> None:
    instance = Instance("pair", "pair", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    assert ((0, "C"), (6, "G")) in set(CompatibleSpace(instance, 2).enumerate(2))


def test_oracle_counts_cache_hits_and_enforces_budget() -> None:
    trace = io.StringIO()
    oracle = Oracle("test", "random", 1, trace)
    first = oracle.get("AAAAAAA")
    assert oracle.get("AAAAAAA") == first
    assert oracle.calls == 1
    assert oracle.hits == 1
    with pytest.raises(RuntimeError, match="budget"):
        oracle.get("CCCCCCC")
    events = [json.loads(line) for line in trace.getvalue().splitlines()]
    assert [e["cached"] for e in events] == [False, True]


def test_search_charges_initial_fold_and_never_changes_frozen_sites() -> None:
    instance = Instance("budget", "budget", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    trace = io.StringIO()
    result = search(instance, "local", 8, 3, 100, 17, trace)
    events = [json.loads(line) for line in trace.getvalue().splitlines()]
    assert 1 <= result.folds <= 8
    assert result.folds == sum(not e["cached"] for e in events)
    assert events[0]["sequence"] == instance.damaged
    for event in events:
        sequence = event["sequence"]
        assert all(sequence[i] == instance.damaged[i] for i in instance.frozen)
        assert sum(a != b for a, b in zip(sequence, instance.damaged, strict=True)) <= 3
    one_fold = search(instance, "random", 1, 3, 100, 17, io.StringIO())
    assert one_fold.folds == 1
    assert not one_fold.success


def test_unchanged_instance_succeeds_without_repair() -> None:
    sequence = "GGGAAACCC"
    instance = Instance(
        "same", "same", "train", sequence, fold(sequence).structure, frozenset({0, 1, 2})
    )
    result = search(instance, "random", 32, 3, 100, 17, io.StringIO())
    assert result.success
    assert result.repair == ()
    assert not result.disruptive
    assert result.folds == 1


def test_input_validation_rejects_malformed_structures_and_masks() -> None:
    instance = Instance("valid", "valid", "train", "AAAAAAA", ".......", frozenset({0, 1, 2}))
    with pytest.raises(ValueError):
        replace(instance, frozen=frozenset({0, 1}))
    with pytest.raises(ValueError):
        replace(instance, damaged="AAANAAA")
    for invalid in ("(...", ")...", "[...]"):
        with pytest.raises(ValueError):
            pairs(invalid)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [1, 8, 32])
def test_all_methods_respect_frozen_sites_and_cold_fold_budgets(
    method: Method, budget: int
) -> None:
    instance = Instance("limits", "limits", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    trace = io.StringIO()
    result = search(instance, method, budget, 3, 50, 17, trace)
    events = [json.loads(line) for line in trace.getvalue().splitlines()]
    mfe = [e for e in events if e["kind"] == "mfe"]
    energy = [e for e in events if e["kind"] == "energy"]
    assert result.folds <= budget
    assert result.folds == sum(not e["cached"] for e in mfe)
    assert result.energy_evaluations == sum(not e["cached"] for e in energy)
    for event in events:
        assert all(event["sequence"][i] == instance.damaged[i] for i in instance.frozen)
        assert sum(a != b for a, b in zip(event["sequence"], instance.damaged, strict=True)) <= 3
        assert event["budget"] == budget
    if method == "portfolio":
        assert result.folds == sum(c.folds for c in result.components)
        assert all(not e["cached"] for e in mfe if e["sequence"] == instance.damaged)


def test_energy_evaluation_is_separate_from_folding_and_has_its_own_cache() -> None:
    trace = io.StringIO()
    oracle = Oracle("energy", "energy", 1, trace)
    energy = oracle.energy("GGGAAACCC", "(((...)))")
    assert oracle.energy("GGGAAACCC", "(((...)))") == energy
    assert oracle.calls == 0
    assert oracle.energy_calls == 1
    assert oracle.energy_hits == 1
    assert oracle.get("GGGAAACCC").structure == "(((...)))"
    assert oracle.calls == 1


def test_feasibility_pruning_preserves_all_extendable_edit_prefixes() -> None:
    instance = Instance("prefix", "prefix", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    oracle = Oracle(instance.id, "beam", 100, io.StringIO())
    ranking = Ranking(instance, oracle.get(instance.damaged), oracle)
    for candidate in CompatibleSpace(instance, 2).enumerate(2):
        for order in itertools.permutations(candidate):
            prefix: tuple[tuple[int, str], ...] = ()
            for edit in order:
                next_prefix = tuple(sorted((*prefix, edit)))
                assert next_prefix in ranking.neighbors(prefix, 2)
                prefix = next_prefix


def test_pair_restriction_prevents_edits_outside_allowed_positions() -> None:
    instance = Instance("pair", "pair", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    space = CompatibleSpace(instance, 3, allowed=frozenset({0, 6}))
    assert space.counts[3] == 0
    assert all(i in {0, 6} for k in (1, 2) for es in space.enumerate(k) for i, _ in es)


def test_beam_crosses_a_plateau_where_strict_greedy_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = Instance("plateau", "plateau", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))

    def scripted_fold(sequence: str) -> Fold:
        return Fold("(.....)" if sequence == "CAAAAAG" else ".......", 0.0)

    monkeypatch.setattr("rna_repair.core.heuristics.fold", scripted_fold)
    greedy_result = search(instance, "greedy", 100, 2, 100, 17, io.StringIO())
    beam_result = search(instance, "beam", 100, 2, 100, 17, io.StringIO())
    assert greedy_result.stop_reason == "greedy_local_minimum"
    assert not greedy_result.success
    assert beam_result.repair == ((0, "C"), (6, "G"))


def test_portfolio_spends_cold_preprocessing_calls_for_each_component() -> None:
    instance = Instance("cold", "cold", "train", "AAAAAAA", "(.....)", frozenset({1, 2, 3}))
    trace = io.StringIO()
    result = search(instance, "portfolio", 32, 2, 50, 17, trace)
    events = [json.loads(line) for line in trace.getvalue().splitlines()]
    initial = [e for e in events if e["kind"] == "mfe" and e["sequence"] == instance.damaged]
    assert len(initial) == len(result.components) == 3
    assert [e["component"] for e in initial] == ["energy", "local", "beam"]
    assert all(e["fold_index"] == 1 and not e["cached"] for e in initial)
    assert result.energy_evaluations > 0


def test_shell_schedule_reports_unqueried_candidates_truthfully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rna_repair.core.heuristics.fold", lambda sequence: Fold("." * len(sequence), 0.0)
    )
    instance = Instance("quota", "quota", "train", "CCAAAGG", "((...))", frozenset({2, 3, 4}))
    result = search(instance, "partner", 20, 3, 50, 17, io.StringIO())
    assert result.compatible_counts == (1, 2, 9, 8)
    assert result.folds == 19
    assert result.stop_reason == "shell_schedule_exhausted"
    assert result.pooled_candidates == 19
    assert result.untested_pool_candidates == 1
