import gzip
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from rna_repair.core.candidates import CompatibleSpace
from rna_repair.core.problem import BASES, PAIRS, Edits, Instance, mutate, pairs

ROOT = Path(__file__).resolve().parents[2]
SOURCE = {
    "candidate_pools.py": Path(__file__).resolve(),
    "candidates.py": ROOT / "rna_repair/core/candidates.py",
    "problem.py": ROOT / "rna_repair/core/problem.py",
}
LEGACY_SOURCE_SHA256 = {
    "candidate_pools.py": "9bfc35718438557f1d0a4e51bb5da8462a6d629a7683e7856e3e21cb9d78f2ef",
    "candidates.py": "647dbb9626d821478a69ce44914d901721eacb642e479992772845e0da0807e8",
    "problem.py": "38e9e0e82fad88b8bfb8886bd3c073a26e027be2e07e19f29393927a8794f8f4",
}


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class CandidatePools:
    instance: Instance
    seed: int
    cap: int
    counts: tuple[int, ...]
    shells: tuple[tuple[Edits, ...], ...]
    generation_seconds: float


def generate(instance: Instance, seed: int, cap: int = 4096) -> CandidatePools:
    if cap < 1:
        raise ValueError("Pool cap must be positive")
    start = time.perf_counter()
    space = CompatibleSpace(instance, 3)
    shells = tuple(
        tuple(space.pool(k, cap, random.Random(f"{seed}:pool:{instance.id}:{k}")))
        for k in (1, 2, 3)
    )
    return CandidatePools(
        instance, seed, cap, tuple(space.counts), shells, time.perf_counter() - start
    )


def save(directory: Path, pools: CandidatePools) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    payload = {
        "version": "uniform-pools-v1",
        "instance": {**asdict(pools.instance), "frozen": sorted(pools.instance.frozen)},
        "seed": pools.seed,
        "cap": pools.cap,
        "counts": pools.counts,
        "generation_seconds": pools.generation_seconds,
        "shells": [
            {
                "k": k,
                "complete": len(shell) == pools.counts[k],
                "candidates": [
                    {"id": f"{pools.instance.id}:{pools.seed}:{k}:{index}", "edits": edits}
                    for index, edits in enumerate(shell)
                ],
            }
            for k, shell in enumerate(pools.shells, 1)
        ],
    }
    with gzip.open(directory / "pools.json.gz", "wt", compresslevel=1) as stream:
        json.dump(payload, stream, separators=(",", ":"))
    manifest = {
        "payload_sha256": checksum(directory / "pools.json.gz"),
        "source_sha256": {name: checksum(path) for name, path in SOURCE.items()},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load(directory: Path, instance: Instance, seed: int, cap: int = 4096) -> CandidatePools:
    manifest = json.loads((directory / "manifest.json").read_text())
    if checksum(directory / "pools.json.gz") != manifest["payload_sha256"]:
        raise ValueError("Changed candidate pool payload")
    current_source = {name: checksum(path) for name, path in SOURCE.items()}
    saved_source = manifest["source_sha256"]
    legacy = saved_source == LEGACY_SOURCE_SHA256
    if saved_source != current_source and not legacy:
        raise ValueError("Candidate generator source changed")
    with gzip.open(directory / "pools.json.gz", "rt") as stream:
        row = json.load(stream)
    expected_instance = {**asdict(instance), "frozen": sorted(instance.frozen)}
    if (
        row["version"] != "uniform-pools-v1"
        or row["instance"] != expected_instance
        or type(row["seed"]) is not int
        or row["seed"] != seed
        or type(row["cap"]) is not int
        or row["cap"] != cap
        or cap < 1
    ):
        raise ValueError("Pool inputs do not match requested instance/seed/cap")
    space = CompatibleSpace(instance, 3)
    if row["counts"] != space.counts or len(row["shells"]) != 3:
        raise ValueError("Invalid pool compatible counts or shells")
    shells = []
    for k, shell in enumerate(row["shells"], 1):
        if (
            shell["k"] != k
            or type(shell["complete"]) is not bool
            or shell["complete"] != (space.counts[k] <= cap)
            or len(shell["candidates"]) != min(space.counts[k], cap)
        ):
            raise ValueError("Invalid pool shell metadata")
        candidates = []
        for index, candidate in enumerate(shell["candidates"]):
            if set(candidate) != {"id", "edits"} or candidate["id"] != (
                f"{instance.id}:{seed}:{k}:{index}"
            ):
                raise ValueError("Invalid candidate identity/schema")
            edits = tuple((i, b) for i, b in candidate["edits"])
            if (
                len(edits) != k
                or len({i for i, _ in edits}) != k
                or any(
                    type(i) is not int
                    or not 0 <= i < len(instance.damaged)
                    or i in instance.frozen
                    or b not in BASES
                    or b == instance.damaged[i]
                    for i, b in edits
                )
                or tuple(sorted(edits)) != edits
            ):
                raise ValueError("Invalid candidate edits")
            sequence = mutate(instance.damaged, edits)
            if any(sequence[i] + sequence[j] not in PAIRS for i, j in pairs(instance.target)):
                raise ValueError("Incompatible candidate")
            candidates.append(edits)
        if len(set(candidates)) != len(candidates):
            raise ValueError("Duplicate pool candidate")
        shells.append(tuple(candidates))
    loaded = CandidatePools(
        instance, seed, cap, tuple(space.counts), tuple(shells), float(row["generation_seconds"])
    )
    if legacy and generate(instance, seed, cap).shells != loaded.shells:
        raise ValueError("Legacy candidate pool differs from current deterministic generator")
    return loaded
