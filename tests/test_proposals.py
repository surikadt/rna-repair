import random

import pytest

from rna_repair.core.candidates import CompatibleSpace, propose
from rna_repair.core.problem import Instance


@pytest.mark.parametrize(
    ("sequence", "target"),
    [
        ("AAAAAAA", "(.....)"),
        ("CCAAAGG", "((...))"),
    ],
)
def test_guided_pools_are_unique_reproducible_subsets_of_exact_shells(
    sequence: str,
    target: str,
) -> None:
    instance = Instance("pool", "pool", "train", sequence, target, frozenset({2, 3, 4}))
    space = CompatibleSpace(instance, 3)
    for k in range(1, 4):
        expected = set(space.enumerate(k))
        for size in {1, 5, max(1, space.counts[k] - 1), space.counts[k] + 1}:
            pool, stats = space.guided_pool(k, size, random.Random(17), instance.frozen)
            repeated = space.guided_pool(k, size, random.Random(17), instance.frozen)
            assert repeated == (pool, stats)
            assert len(pool) == len(set(pool)) == min(size, space.counts[k])
            assert set(pool) <= expected
            assert stats.uniform + stats.guided + stats.fallback == len(pool)
            if size >= space.counts[k]:
                assert pool == list(space.enumerate(k))
                assert stats.guided == stats.fallback == stats.weighted_attempts == 0


def test_concentrated_guidance_uses_uniform_complement_without_losing_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = Instance("fallback", "fallback", "train", "AAAAAAA", "(.....)", frozenset({2, 3, 4}))
    space = CompatibleSpace(instance, 3)
    rng = random.Random(17)
    monkeypatch.setattr(rng, "random", lambda: 0.0)
    size = space.counts[3] - 1
    pool, stats = space.guided_pool(3, size, rng, instance.frozen)
    assert stats.fallback > 0
    assert stats.weighted_attempts == max(100, 20 * (size - size // 2))
    assert len(pool) == len(set(pool)) == size
    assert set(pool) < set(space.enumerate(3))


def test_uniform_policy_preserves_the_original_pool_and_rng_state() -> None:
    instance = Instance("uniform", "uniform", "train", "AAAAAAA", "(.....)", frozenset({2, 3, 4}))
    space = CompatibleSpace(instance, 3)
    old_rng, new_rng = random.Random(17), random.Random(17)
    expected = space.pool(3, 5, old_rng)
    actual, stats = propose(space, 3, 5, new_rng, "uniform", instance.frozen)
    assert actual == expected
    assert old_rng.getstate() == new_rng.getstate()
    assert stats.uniform == 5 and stats.guided == stats.fallback == 0


def test_mixed_pool_keeps_the_matched_uniform_control_prefix() -> None:
    instance = Instance("matched", "matched", "train", "AAAAAAA", "(.....)", frozenset({2, 3, 4}))
    space = CompatibleSpace(instance, 3)
    control = space.pool(3, 10, random.Random(17))
    mixed, stats = space.guided_pool(3, 10, random.Random(17), instance.frozen)
    assert mixed[:5] == control[:5]
    assert stats.uniform == 5
