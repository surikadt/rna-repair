import io
import itertools
import json
import random
from dataclasses import replace

import pytest

from candidates import CompatibleSpace
from heuristics import Oracle, fold, search
from problem import BASES, PAIRS, Instance, mutate, pairs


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
