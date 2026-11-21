import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TextIO

import RNA

from rna_repair.core.candidate_pools import CandidatePools
from rna_repair.core.candidates import CompatibleSpace, PoolStats, ProposalPolicy, propose
from rna_repair.core.folding import Fold, fold, model
from rna_repair.core.problem import BASES, PAIRS, Edits, Instance, mutate, pairs

Method = Literal[
    "random",
    "local",
    "energy",
    "partner",
    "greedy",
    "beam",
    "portfolio",
    "boosted",
    "mlp",
    "gnn",
    "gnn_energy",
    "feedback",
    "feedback_static",
]
METHODS: tuple[Method, ...] = (
    "random",
    "local",
    "energy",
    "partner",
    "greedy",
    "beam",
    "portfolio",
)


class Oracle:
    def __init__(
        self,
        instance_id: str,
        method: str,
        budget: int,
        trace: TextIO,
        portfolio_budget: int | None = None,
    ) -> None:
        self.instance_id = instance_id
        self.method = method
        self.budget = budget
        self.trace = trace
        self.portfolio_budget = portfolio_budget
        self.cache: dict[str, Fold] = {}
        self.energy_cache: dict[tuple[str, str], int] = {}
        self.calls = 0
        self.hits = 0
        self.fold_seconds = 0.0
        self.energy_calls = 0
        self.energy_hits = 0
        self.energy_seconds = 0.0

    def record(self, sequence: str, result: Fold, cached: bool, kind: str, phase: str) -> None:
        self.trace.write(
            json.dumps(
                {
                    "instance_id": self.instance_id,
                    "method": "portfolio" if self.portfolio_budget is not None else self.method,
                    "component": self.method if self.portfolio_budget is not None else "",
                    "budget": self.portfolio_budget
                    if self.portfolio_budget is not None
                    else self.budget,
                    "allocation": self.budget,
                    "phase": phase,
                    "kind": kind,
                    "fold_index": self.calls,
                    "energy_index": self.energy_calls,
                    "cached": cached,
                    "sequence": sequence,
                    "structure": result.structure,
                    "energy": result.energy,
                }
            )
            + "\n"
        )
        self.trace.flush()

    def get(self, sequence: str, phase: str = "search") -> Fold:
        cached = sequence in self.cache
        if cached:
            self.hits += 1
            result = self.cache[sequence]
        else:
            if self.calls >= self.budget:
                raise RuntimeError("Folding budget exhausted")
            start = time.perf_counter()
            result = fold(sequence)
            self.fold_seconds += time.perf_counter() - start
            self.cache[sequence] = result
            self.calls += 1
        self.record(sequence, result, cached, "mfe", phase)
        return result

    def energy(self, sequence: str, structure: str) -> int:
        key = sequence, structure
        cached = key in self.energy_cache
        if cached:
            self.energy_hits += 1
            energy = self.energy_cache[key]
        else:
            start = time.perf_counter()
            value = RNA.fold_compound(sequence, model(), RNA.OPTION_EVAL_ONLY).eval_structure(
                structure
            )
            energy = int(round(100 * value))
            self.energy_seconds += time.perf_counter() - start
            self.energy_cache[key] = energy
            self.energy_calls += 1
        self.record(sequence, Fold(structure, energy / 100), cached, "energy", "scoring")
        return energy


class Ranking:
    def __init__(self, instance: Instance, damaged: Fold, oracle: Oracle) -> None:
        self.instance = instance
        self.damaged = damaged
        self.oracle = oracle
        self.target_pairs = pairs(instance.target)
        self.gained = pairs(damaged.structure) - self.target_pairs
        self.lost = self.target_pairs - pairs(damaged.structure)
        self.lost_positions = frozenset(i for pair in self.lost for i in pair)
        partners = {i: j for a, b in self.target_pairs for i, j in ((a, b), (b, a))}
        self.focus = (
            instance.frozen
            | {partners[i] for i in instance.frozen if i in partners}
            | {i for pair in self.gained | self.lost for i in pair}
        )

    def structural(self, edits: Edits) -> tuple[int, int, int, Edits]:
        sequence = mutate(self.instance.damaged, edits)
        killed = sum(sequence[i] + sequence[j] not in PAIRS for i, j in self.gained)
        covered = sum(i in self.lost_positions for i, _ in edits)
        distance = sum(min(abs(i - j) for j in self.focus) for i, _ in edits)
        return -killed, -covered, distance, edits

    def energy(self, edits: Edits) -> tuple[int, int, float, int, int, Edits]:
        structural = self.structural(edits)
        sequence = mutate(self.instance.damaged, edits)
        energy = self.oracle.energy(sequence, self.instance.target)
        gap = (
            energy - self.oracle.energy(sequence, self.damaged.structure)
            if structural[0] == 0
            else -math.inf
        )
        return structural[0], structural[1], gap, energy, structural[2], edits

    def neighbors(self, edits: Edits, max_edits: int) -> list[Edits]:
        immutable = self.instance.frozen | {i for i, _ in edits}
        candidates: list[Edits] = []
        for i, current in enumerate(self.instance.damaged):
            if i in immutable:
                continue
            for base in BASES:
                if base == current:
                    continue
                proposed = tuple(sorted((*edits, (i, base))))
                sequence = mutate(self.instance.damaged, proposed)
                fixed = immutable | {i}
                broken = [
                    (a, b) for a, b in self.target_pairs if sequence[a] + sequence[b] not in PAIRS
                ]
                if len(broken) > max_edits - len(proposed):
                    continue
                if any(a in fixed and b in fixed for a, b in broken):
                    continue
                candidates.append(proposed)
        candidates.sort(key=self.structural)
        return candidates


@dataclass(frozen=True)
class Outcome:
    repair: Edits | None
    reason: str


def greedy(ranking: Ranking, max_edits: int) -> Outcome:
    instance, oracle = ranking.instance, ranking.oracle
    edits: Edits = ()
    distance = len(pairs(ranking.damaged.structure) ^ ranking.target_pairs)
    while len(edits) < max_edits:
        best = edits
        best_distance = distance
        for candidate in ranking.neighbors(edits, max_edits):
            if oracle.calls >= oracle.budget:
                return Outcome(None, "fold_budget")
            result = oracle.get(mutate(instance.damaged, candidate))
            candidate_distance = len(pairs(result.structure) ^ ranking.target_pairs)
            if candidate_distance == 0:
                return Outcome(candidate, "witness")
            if candidate_distance < best_distance:
                best, best_distance = candidate, candidate_distance
        if best == edits:
            return Outcome(None, "greedy_local_minimum")
        edits, distance = best, best_distance
    return Outcome(None, "edit_budget")


def beam(ranking: Ranking, max_edits: int, width: int, expansions: int) -> Outcome:
    instance, oracle = ranking.instance, ranking.oracle

    def score(edits: Edits, result: Fold) -> tuple[int, int, float, int, Edits]:
        sequence = mutate(instance.damaged, edits)
        broken = sum(sequence[i] + sequence[j] not in PAIRS for i, j in ranking.target_pairs)
        gap = (
            oracle.energy(sequence, instance.target) - int(round(100 * result.energy))
            if not broken
            else math.inf
        )
        return broken, len(pairs(result.structure) ^ ranking.target_pairs), gap, len(edits), edits

    frontier: list[tuple[tuple[int, int, float, int, Edits], Edits]] = [
        (score((), ranking.damaged), ())
    ]
    neighbors: dict[Edits, list[Edits]] = {}
    cursors: dict[Edits, int] = {}
    seen: set[Edits] = {()}
    while frontier and oracle.calls < oracle.budget:
        frontier = sorted(frontier)[:width]
        state = frontier[0]
        _, edits = state
        if edits not in neighbors:
            neighbors[edits] = ranking.neighbors(edits, max_edits)
            cursors[edits] = 0
        candidates = neighbors[edits]
        new_states = []
        for _ in range(expansions):
            index = cursors[edits]
            while index < len(candidates) and candidates[index] in seen:
                index += 1
            cursors[edits] = index
            if index >= len(candidates) or oracle.calls >= oracle.budget:
                break
            candidate = candidates[index]
            cursors[edits] += 1
            seen.add(candidate)
            result = oracle.get(mutate(instance.damaged, candidate))
            if result.structure == instance.target:
                return Outcome(candidate, "witness")
            if len(candidate) < max_edits:
                new_states.append((score(candidate, result), candidate))
        if cursors[edits] >= len(candidates):
            frontier.remove(state)
        frontier.extend(new_states)
    return Outcome(None, "fold_budget" if oracle.calls >= oracle.budget else "beam_exhausted")


@dataclass(frozen=True)
class Result:
    instance_id: str
    sequence_id: str
    component: str
    method: Method
    budget: int
    success: bool
    disruptive: bool
    repair: Edits | None
    folds: int
    cache_hits: int
    fold_seconds: float
    wall_seconds: float
    overhead_seconds: float
    compatible_counts: tuple[int, ...]
    stop_reason: str
    energy_evaluations: int
    energy_cache_hits: int
    energy_seconds: float
    pooled_candidates: int = 0
    untested_pool_candidates: int = 0
    components: tuple["Result", ...] = ()
    proposal_policy: ProposalPolicy = "uniform"
    proposal_stats: tuple[PoolStats, ...] = ()


def search(
    instance: Instance,
    method: Method,
    budget: int,
    max_edits: int,
    pool_size: int,
    seed: int,
    trace: TextIO,
    *,
    beam_width: int = 8,
    beam_expansions: int = 4,
    portfolio_budget: int | None = None,
    proposal_policy: ProposalPolicy = "uniform",
    pools: CandidatePools | None = None,
    order_candidates: Callable[[Ranking, list[Edits]], list[Edits]] | None = None,
    observe_candidate: Callable[[Edits, Fold], None] | None = None,
    rerank_every: int = 0,
) -> Result:
    if pools is not None and (
        pools.instance != instance
        or pools.seed != seed
        or pools.cap != pool_size
        or max_edits != 3
        or proposal_policy != "uniform"
        or method
        not in ("energy", "boosted", "mlp", "gnn", "gnn_energy", "feedback", "feedback_static")
    ):
        raise ValueError("Saved pools require matched uniform Energy/learned inputs")
    if method in ("boosted", "mlp", "gnn", "gnn_energy", "feedback", "feedback_static") and (
        pools is None or order_candidates is None
    ):
        raise ValueError("Learned search requires saved pools and a scorer")
    if order_candidates is not None and method not in (
        "energy",
        "boosted",
        "mlp",
        "gnn",
        "gnn_energy",
        "feedback",
        "feedback_static",
    ):
        raise ValueError("Custom ordering is restricted to Energy/learned pool comparisons")
    if rerank_every < 0 or (
        rerank_every
        and (method != "feedback" or order_candidates is None or observe_candidate is None)
    ):
        raise ValueError("Feedback refresh requires a scorer and charged observations")
    if observe_candidate is not None and method != "feedback":
        raise ValueError("Only feedback search may consume candidate responses")
    start = time.perf_counter()
    if method == "portfolio":
        components = []
        total = 0
        allocations: tuple[tuple[Method, int], ...] = (
            ("energy", budget // 2),
            ("local", budget // 4),
            ("beam", budget),
        )
        for name, allocation in allocations:
            allocated = min(allocation, budget - total)
            if allocated < 1:
                continue
            component = search(
                instance,
                name,
                allocated,
                max_edits,
                pool_size,
                seed,
                trace,
                beam_width=beam_width,
                beam_expansions=beam_expansions,
                portfolio_budget=budget,
                proposal_policy=proposal_policy,
            )
            components.append(component)
            total += component.folds
            if component.success:
                break
        winner = next((c for c in components if c.success), None)
        return Result(
            instance.id,
            instance.sequence_id,
            instance.component,
            method,
            budget,
            winner is not None,
            components[0].disruptive,
            winner.repair if winner is not None else None,
            total,
            sum(c.cache_hits for c in components),
            sum(c.fold_seconds for c in components),
            time.perf_counter() - start,
            sum(c.overhead_seconds for c in components),
            components[0].compatible_counts,
            "witness" if winner is not None else "portfolio_exhausted",
            sum(c.energy_evaluations for c in components),
            sum(c.energy_cache_hits for c in components),
            sum(c.energy_seconds for c in components),
            sum(c.pooled_candidates for c in components),
            sum(c.untested_pool_candidates for c in components),
            tuple(components),
            proposal_policy=proposal_policy,
            proposal_stats=tuple(s for c in components for s in c.proposal_stats),
        )
    oracle = Oracle(instance.id, method, budget, trace, portfolio_budget)
    damaged = oracle.get(instance.damaged)
    disruptive = damaged.structure != instance.target
    space = CompatibleSpace(instance, max_edits)
    ranking = Ranking(instance, damaged, oracle)
    outcome = Outcome(() if not disruptive else None, "witness")
    pooled = 0
    tested = 0
    proposal_stats: list[PoolStats] = []
    if disruptive and not any(space.counts[1:]):
        outcome = Outcome(None, "no_compatible_candidate_within_edit_budget")
    elif disruptive and method == "greedy":
        outcome = greedy(ranking, max_edits)
    elif disruptive and method == "beam":
        outcome = beam(ranking, max_edits, beam_width, beam_expansions)
    elif disruptive:
        if method == "partner":
            space = CompatibleSpace(instance, max_edits, allowed=ranking.lost_positions)
        active = [k for k in range(1, max_edits + 1) if space.counts[k]]
        pooled = sum(min(space.counts[k], pool_size) for k in active)
        outcome = Outcome(None, "candidate_pool_exhausted")
        for index, k in enumerate(active):
            if oracle.calls >= budget:
                break
            rng = random.Random(f"{seed}:pool:{instance.id}:{k}")
            if pools is None:
                candidates, pool_stats = propose(
                    space, k, pool_size, rng, proposal_policy, ranking.focus
                )
            else:
                candidates = list(pools.shells[k - 1])
                pool_stats = PoolStats(k, len(candidates), len(candidates), 0, 0, 0)
            proposal_stats.append(pool_stats)
            if order_candidates is not None:
                ordered = order_candidates(ranking, candidates.copy())
                if len(ordered) != len(candidates) or set(ordered) != set(candidates):
                    raise ValueError("Scorer must return a permutation of the fixed pool")
                candidates = ordered
            elif method == "random":
                rng.shuffle(candidates)
            elif method == "energy":
                candidates.sort(key=ranking.energy)
            elif method == "partner":
                candidates.sort(key=ranking.structural)
            else:
                candidates.sort(
                    key=lambda es: (sum(min(abs(i - j) for j in ranking.focus) for i, _ in es), es)
                )
            quota = max(1, (budget - oracle.calls) // (len(active) - index))
            before = oracle.calls
            cursor = 0
            while cursor < len(candidates):
                if oracle.calls >= budget or oracle.calls - before >= quota:
                    break
                edits = candidates[cursor]
                cursor += 1
                tested += 1
                prediction = oracle.get(mutate(instance.damaged, edits))
                if prediction.structure == instance.target:
                    outcome = Outcome(edits, "witness")
                    break
                if observe_candidate is not None:
                    observe_candidate(edits, prediction)
                if (
                    rerank_every
                    and (oracle.calls - before) % rerank_every == 0
                    and oracle.calls < budget
                    and oracle.calls - before < quota
                    and cursor < len(candidates)
                ):
                    assert order_candidates is not None
                    remaining = candidates[cursor:]
                    ordered = order_candidates(ranking, remaining.copy())
                    if len(ordered) != len(remaining) or set(ordered) != set(remaining):
                        raise ValueError("Feedback must permute only untested pool candidates")
                    candidates[cursor:] = ordered
            if outcome.repair is not None:
                break
        if outcome.repair is None:
            outcome = Outcome(
                None,
                "fold_budget"
                if oracle.calls >= budget
                else "shell_schedule_exhausted"
                if tested < pooled
                else "candidate_pool_exhausted",
            )
    wall_seconds = time.perf_counter() - start
    return Result(
        instance.id,
        instance.sequence_id,
        instance.component,
        method,
        budget,
        outcome.repair is not None,
        disruptive,
        outcome.repair,
        oracle.calls,
        oracle.hits,
        oracle.fold_seconds,
        wall_seconds,
        wall_seconds - oracle.fold_seconds - oracle.energy_seconds,
        tuple(space.counts),
        outcome.reason,
        oracle.energy_calls,
        oracle.energy_hits,
        oracle.energy_seconds,
        pooled,
        pooled - tested,
        proposal_policy=proposal_policy,
        proposal_stats=tuple(proposal_stats),
    )
