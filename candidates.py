import itertools
import random
from collections.abc import Iterator

from problem import BASES, PAIRS, Edits, Instance, pairs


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
