"""Rebuild the historical component map without running exploratory folds."""

import collections
import itertools
import json
import math
import random

from rapidfuzz.distance import Levenshtein
from inventory import BINS, CFG, ROOT, UnionFind, read_csv, split_of, write_csv


def main() -> None:
    records = [row for row in read_csv("sequences.csv") if int(row["acgu_only"])]
    rng = random.Random(CFG["seed"])
    low, high = CFG["uniform_range"]
    uniform_pool = [row for row in records if low <= int(row["length"]) <= high]
    tasks = rng.sample(uniform_pool, min(CFG["uniform_sequences"], len(uniform_pool)))
    for label, low, high in BINS:
        subset = [row for row in records if low <= int(row["length"]) <= high]
        by_type: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
        for row in subset:
            by_type[row["primary_type"]].append(row)
        count = (
            CFG["stratified_over_500_sequences"]
            if label == "over-500"
            else CFG["stratified_sequences_per_bin"]
        )
        for _ in range(count):
            kind = rng.choice(sorted(by_type))
            tasks.append(rng.choice(by_type[kind]))
    unique = {row["sequence_id"]: row for row in tasks}
    groups = UnionFind({row["family_group"] for row in unique.values()})
    for left, right in itertools.combinations(unique.values(), 2):
        maximum = max(int(left["length"]), int(right["length"]))
        cutoff = math.floor((1 - CFG["near_identity_guard"]) * maximum + 1e-8)
        if abs(int(left["length"]) - int(right["length"])) <= cutoff:
            if Levenshtein.distance(
                left["sequence"], right["sequence"], score_cutoff=cutoff
            ) <= cutoff:
                groups.union(left["family_group"], right["family_group"])
    mapping = {group: groups.find(group) for group in groups.parent}
    write_csv(
        "split_component_map.csv",
        [
            {"inventory_group": group, "benchmark_group": parent, "split": split_of(parent)}
            for group, parent in sorted(mapping.items())
        ],
    )
    print(json.dumps({"sampled_sequences": len(unique), "mapped_groups": len(mapping)}))


if __name__ == "__main__":
    main()
