import itertools
import random
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from rna_repair.core.problem import BASES, PAIRS, Edits, Instance, pairs

ProposalPolicy = Literal["uniform", "mixed"]


@dataclass(frozen=True)
class PoolStats:
    shell: int
    candidates: int
    uniform: int
    guided: int
    fallback: int
    weighted_attempts: int


class CompatibleSpace:
    def __init__(
        self, instance: Instance, max_edits: int, allowed: frozenset[int] | None = None
    ) -> None:
        target_pairs = sorted(pairs(instance.target))
        paired = {i for pair in target_pairs for i in pair}
        sites = [*target_pairs, *((i,) for i in range(len(instance.damaged)) if i not in paired)]
        self.blocks: list[list[Edits]] = []
        for block in sites:
            choices = [
                instance.damaged[i]
                if i in instance.frozen or allowed is not None and i not in allowed
                else BASES
                for i in block
            ]
            options: list[Edits] = []
            for bases in itertools.product(*choices):
                if len(block) == 2 and "".join(bases) not in PAIRS:
                    continue
                options.append(
                    tuple(
                        (i, b)
                        for i, b in zip(block, bases, strict=True)
                        if b != instance.damaged[i]
                    )
                )
            self.blocks.append(sorted(options, key=lambda edits: (len(edits), edits)))
        self.suffix = [[0] * (max_edits + 1) for _ in range(len(self.blocks) + 1)]
        self.suffix[-1][0] = 1
        for index in range(len(self.blocks) - 1, -1, -1):
            for edits in self.blocks[index]:
                for k in range(len(edits), max_edits + 1):
                    self.suffix[index][k] += self.suffix[index + 1][k - len(edits)]
        self.counts = self.suffix[0]

    def enumerate(self, k: int) -> Iterator[Edits]:
        def visit(index: int, remaining: int, edits: Edits) -> Iterator[Edits]:
            if index == len(self.blocks):
                if remaining == 0:
                    yield tuple(sorted(edits))
                return
            for option in self.blocks[index]:
                cost = len(option)
                if cost <= remaining and self.suffix[index + 1][remaining - cost]:
                    yield from visit(index + 1, remaining - cost, edits + option)

        yield from visit(0, k, ())

    def at(self, k: int, rank: int) -> Edits:
        if not 0 <= rank < self.counts[k]:
            raise IndexError(rank)
        edits: list[tuple[int, str]] = []
        remaining = k
        for index, options in enumerate(self.blocks):
            for option in options:
                cost = len(option)
                count = self.suffix[index + 1][remaining - cost] if cost <= remaining else 0
                if rank < count:
                    edits.extend(option)
                    remaining -= cost
                    break
                rank -= count
        return tuple(sorted(edits))

    def pool(self, k: int, size: int, rng: random.Random) -> list[Edits]:
        count = self.counts[k]
        if count <= size:
            return list(self.enumerate(k))
        return [self.at(k, rank) for rank in rng.sample(range(count), size)]

    def guided_pool(
        self, k: int, size: int, rng: random.Random, focus: frozenset[int]
    ) -> tuple[list[Edits], PoolStats]:
        count = self.counts[k]
        if count <= size:
            return list(self.enumerate(k)), PoolStats(k, count, count, 0, 0, 0)
        weights = []
        for options in self.blocks:
            values = []
            for edits in options:
                weight = 1.0
                for i, _ in edits:
                    weight /= 1 + min(abs(i - j) for j in focus)
                values.append(weight)
            weights.append(values)
        suffix = [[0.0] * (k + 1) for _ in range(len(self.blocks) + 1)]
        suffix[-1][0] = 1.0
        for index in range(len(self.blocks) - 1, -1, -1):
            for edits, weight in zip(self.blocks[index], weights[index], strict=True):
                for remaining in range(len(edits), k + 1):
                    suffix[index][remaining] += weight * suffix[index + 1][remaining - len(edits)]
        uniform = size // 2
        control = rng.sample(range(count), size)
        ranks = set(control[:uniform])
        candidates = [self.at(k, rank) for rank in control[:uniform]]
        attempts = 0
        while len(ranks) < size and attempts < max(100, 20 * (size - uniform)):
            attempts += 1
            remaining, rank = k, 0
            edits_list: list[tuple[int, str]] = []
            for index, options in enumerate(self.blocks):
                masses = [
                    w * suffix[index + 1][remaining - len(es)] if len(es) <= remaining else 0.0
                    for es, w in zip(options, weights[index], strict=True)
                ]
                u = rng.random() * sum(masses)
                positive = [i for i, mass in enumerate(masses) if mass > 0]
                chosen = positive[-1]
                for option_index in positive:
                    u -= masses[option_index]
                    if u < 0:
                        chosen = option_index
                        break
                for option in options[:chosen]:
                    if len(option) <= remaining:
                        rank += self.suffix[index + 1][remaining - len(option)]
                option = options[chosen]
                edits_list.extend(option)
                remaining -= len(option)
            if rank not in ranks:
                ranks.add(rank)
                candidates.append(tuple(sorted(edits_list)))
        guided = len(ranks) - uniform
        fallback = size - len(ranks)
        excluded = sorted(ranks)
        for compressed in rng.sample(range(count - len(ranks)), fallback):
            low, high = compressed, compressed + len(excluded)
            while low < high:
                middle = (low + high) // 2
                if middle - bisect_right(excluded, middle) < compressed:
                    low = middle + 1
                else:
                    high = middle
            candidates.append(self.at(k, low))
        return candidates, PoolStats(k, size, uniform, guided, fallback, attempts)


def propose(
    space: CompatibleSpace,
    k: int,
    size: int,
    rng: random.Random,
    policy: ProposalPolicy,
    focus: frozenset[int],
) -> tuple[list[Edits], PoolStats]:
    if policy == "mixed":
        return space.guided_pool(k, size, rng, focus)
    candidates = space.pool(k, size, rng)
    return candidates, PoolStats(k, len(candidates), len(candidates), 0, 0, 0)
