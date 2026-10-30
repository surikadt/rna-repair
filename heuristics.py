import json
import random
import time
from dataclasses import dataclass
from typing import Literal, TextIO

import RNA

from candidates import CompatibleSpace
from problem import Edits, Instance, mutate, pairs

Method = Literal["random", "local"]


@dataclass(frozen=True)
class Fold:
    structure: str
    energy: float


def fold(sequence: str) -> Fold:
    settings = RNA.md()
    settings.temperature = 37.0
    settings.dangles = 2
    structure, energy = RNA.fold_compound(sequence, settings, RNA.OPTION_MFE).mfe()
    return Fold(str(structure), float(energy))


class Oracle:
    def __init__(self, instance_id: str, method: str, budget: int, trace: TextIO) -> None:
        self.instance_id = instance_id
        self.method = method
        self.budget = budget
        self.trace = trace
        self.cache: dict[str, Fold] = {}
        self.calls = 0
        self.hits = 0
        self.fold_seconds = 0.0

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
        self.trace.write(
            json.dumps(
                {
                    "instance_id": self.instance_id,
                    "method": self.method,
                    "budget": self.budget,
                    "phase": phase,
                    "fold_index": self.calls,
                    "cached": cached,
                    "sequence": sequence,
                    "structure": result.structure,
                    "energy": result.energy,
                }
            )
            + "\n"
        )
        self.trace.flush()
        return result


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
    planning_seconds: float
    compatible_counts: tuple[int, ...]
    stop_reason: str


def search(
    instance: Instance,
    method: Method,
    budget: int,
    max_edits: int,
    pool_size: int,
    seed: int,
    trace: TextIO,
) -> Result:
    start = time.perf_counter()
    oracle = Oracle(instance.id, method, budget, trace)
    damaged = oracle.get(instance.damaged)
    disruptive = damaged.structure != instance.target
    planning_start = time.perf_counter()
    space = CompatibleSpace(instance, max_edits)
    planning_seconds = time.perf_counter() - planning_start
    target_pairs = pairs(instance.target)
    partners = {i: j for a, b in target_pairs for i, j in ((a, b), (b, a))}
    focus = (
        instance.frozen
        | {partners[i] for i in instance.frozen if i in partners}
        | {i for pair in target_pairs ^ pairs(damaged.structure) for i in pair}
    )
    repair: Edits | None = None if disruptive else ()
    active = [k for k in range(1, max_edits + 1) if space.counts[k]]
    for index, k in enumerate(active):
        if repair is not None or oracle.calls >= budget:
            break
        planning_start = time.perf_counter()
        rng = random.Random(f"{seed}:pool:{instance.id}:{k}")
        candidates = space.pool(k, pool_size, rng)
        if method == "random":
            rng.shuffle(candidates)
        else:
            candidates.sort(key=lambda es: (sum(min(abs(i - j) for j in focus) for i, _ in es), es))
        planning_seconds += time.perf_counter() - planning_start
        quota = max(1, (budget - oracle.calls) // (len(active) - index))
        before = oracle.calls
        for edits in candidates:
            if oracle.calls >= budget or oracle.calls - before >= quota:
                break
            if oracle.get(mutate(instance.damaged, edits)).structure == instance.target:
                repair = edits
                break
    reason = (
        "witness"
        if repair is not None
        else "no_compatible_candidate_within_edit_budget"
        if not active
        else "fold_budget"
        if oracle.calls >= budget
        else "candidate_pool_exhausted"
    )
    return Result(
        instance.id,
        instance.sequence_id,
        instance.component,
        method,
        budget,
        repair is not None,
        disruptive,
        repair,
        oracle.calls,
        oracle.hits,
        oracle.fold_seconds,
        time.perf_counter() - start,
        planning_seconds,
        tuple(space.counts),
        reason,
    )
