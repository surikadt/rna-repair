import numpy as np
import pytest

from rna_repair.analysis.heuristic_families import (
    Recipe,
    menu,
    paired_interval,
    replay,
    select_recipe,
)


def test_cold_portfolios_charge_preprocessing_and_stop_after_success() -> None:
    outcomes = {
        ("energy", 16): (np.array([[True, False]]), np.array([[3.0, 16.0]])),
        ("beam", 16): (np.array([[False, True]]), np.array([[16.0, 7.0]])),
    }
    success, folds = replay((("energy", 16), ("beam", 16)), outcomes)
    assert success.tolist() == [[True, True]]
    assert folds.tolist() == [[3.0, 23.0]]
    with pytest.raises(ValueError, match="distinct"):
        replay((("energy", 16), ("energy", 16)), outcomes)


def test_selection_never_uses_dev_outcomes_and_does_not_count_seeds_as_parents() -> None:
    outcomes = {
        ("energy", 32): (
            np.array([[True, True, False], [False, False, False]]),
            np.full((2, 3), 32.0),
        ),
        ("local", 32): (
            np.array([[True, False, False], [True, True, True]]),
            np.full((2, 3), 32.0),
        ),
    }
    recipes: list[Recipe] = [(("energy", 32),), (("local", 32),)]
    fit = np.array([True, False])
    assert select_recipe(recipes, outcomes, fit) == (("energy", 32),)
    outcomes["local", 32][0][1] = False
    assert select_recipe(recipes, outcomes, fit) == (("energy", 32),)
    with pytest.raises(ValueError, match="fitting"):
        select_recipe(recipes, outcomes, np.array([False, False]))


def test_menu_has_no_budget_overruns_or_duplicate_arms() -> None:
    for budget in (32, 128, 512):
        recipes = menu(budget)
        assert len(recipes) == len(set(recipes))
        for recipe in recipes:
            assert 0 < sum(cap for _, cap in recipe) <= budget
            assert len({method for method, _ in recipe}) == len(recipe)
        assert (("energy", budget),) in recipes
        assert (("energy", budget // 2), ("beam", budget // 2)) in recipes


def test_component_bootstrap_keeps_related_parents_together() -> None:
    differences = np.array([1.0, 1.0, -1.0])
    interval = paired_interval(differences, ["a", "a", "b"])
    assert interval == [-1.0, 1.0]
    assert paired_interval(differences, ["a", "a", "a"]) is None
    assert paired_interval(np.zeros(3), ["a", "a", "b"]) == [0.0, 0.0]
