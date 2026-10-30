import csv
import json
from dataclasses import dataclass
from pathlib import Path

BASES = "ACGU"
PAIRS = frozenset({"AU", "UA", "CG", "GC", "GU", "UG"})
Edits = tuple[tuple[int, str], ...]


def pairs(structure: str) -> frozenset[tuple[int, int]]:
    stack: list[int] = []
    result: set[tuple[int, int]] = set()
    for index, symbol in enumerate(structure):
        if symbol == "(":
            stack.append(index)
        elif symbol == ")" and stack:
            result.add((stack.pop(), index))
        elif symbol != ".":
            raise ValueError(f"Invalid dot-bracket structure: {structure}")
    if stack:
        raise ValueError(f"Unbalanced structure: {structure}")
    return frozenset(result)


def mutate(sequence: str, edits: Edits) -> str:
    bases = list(sequence)
    for position, base in edits:
        bases[position] = base
    return "".join(bases)


@dataclass(frozen=True)
class Instance:
    id: str
    sequence_id: str
    component: str
    damaged: str
    target: str
    frozen: frozenset[int]

    def __post_init__(self) -> None:
        if not self.damaged or set(self.damaged) - set(BASES):
            raise ValueError(f"{self.id}: expected an A/C/G/U sequence")
        if len(self.target) != len(self.damaged):
            raise ValueError(f"{self.id}: sequence/structure length mismatch")
        pairs(self.target)
        if len(self.frozen) != 3 or not all(0 <= i < len(self.damaged) for i in self.frozen):
            raise ValueError(f"{self.id}: expected three distinct frozen positions")


def load_instances(path: Path, limit: int) -> list[Instance]:
    instances: list[Instance] = []
    seen: set[str] = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["protocol"] != "A" or int(row["m"]) != 3:
                continue
            if row["provisional_split"] != "train":
                raise ValueError("This development runner accepts training components only")
            instance = Instance(
                id=row["instance_id"],
                sequence_id=row["sequence_id"],
                component=row["family_group"],
                damaged=row["damaged_sequence"],
                target=row["target_structure"],
                frozen=frozenset(int(i) - 1 for i in json.loads(row["frozen_positions"])),
            )
            if instance.sequence_id in seen:
                raise ValueError(f"Repeated original: {instance.sequence_id}")
            seen.add(instance.sequence_id)
            instances.append(instance)
            if len(instances) == limit:
                break
    if not instances:
        raise ValueError("Input contains no eligible joint-uniform three-mutation instances")
    return instances
