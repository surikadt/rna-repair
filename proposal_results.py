import argparse
import contextlib
import hashlib
import json
import random
import shutil
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from problem import PAIRS, mutate, pairs


@dataclass(frozen=True)
class Observation:
    instance_id: str
    component: str
    policy: str
    seed: int
    budget: int
    success: bool
    disruptive: bool
    folds: int
    energy_calls: int
    repair_size: int | None


@dataclass(frozen=True)
class SeedResult:
    seed: int
    uniform_successes: int
    mixed_successes: int
    mixed_only: int
    uniform_only: int


@dataclass(frozen=True)
class Metric:
    population: str
    originals: int
    components: int
    budget: int
    uniform_rate: float
    mixed_rate: float
    difference: float
    component_bootstrap_ci: tuple[float, float]
    per_seed: tuple[SeedResult, ...]


def component_bootstrap(
    values: dict[str, float], components: dict[str, str], replicates: int, seed: int
) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for iid, value in values.items():
        groups[components[iid]].append(value)
    sums = {group: sum(entries) for group, entries in groups.items()}
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        draw = rng.choices(sorted(groups), k=len(groups))
        samples.append(sum(sums[g] for g in draw) / sum(len(groups[g]) for g in draw))
    return sorted(samples)


def analyze(run: Path, output: Path) -> dict[str, object]:
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Study must be complete")
    for name, checksum in json.loads((run / "artifacts.sha256.json").read_text()).items():
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Changed study artifact: {name}")
    plan = json.loads((run / "plan.json").read_text())
    jobs = list(map(json.loads, (run / "child-results.jsonl").read_text().splitlines()))
    observations: list[Observation] = []
    components: dict[str, str] = {}
    obstructions: dict[str, bool] = {}
    guidance: Counter[str] = Counter()
    total_events = 0
    for job in jobs:
        child = Path(job["path"])
        if json.loads((child / "status.json").read_text())["status"] != "completed":
            raise ValueError("Incomplete child")
        if (
            hashlib.sha256((child / "artifacts.sha256.json").read_bytes()).hexdigest()
            != job["artifact_manifest_sha256"]
        ):
            raise ValueError("Changed child manifest")
        for name, checksum in json.loads((child / "artifacts.sha256.json").read_text()).items():
            if hashlib.sha256((child / name).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Changed child artifact: {child / name}")
        config = json.loads((child / "config.json").read_text())
        assert config["proposal_policy"] == job["policy"] and config["seed"] == job["seed"]
        instances = {i["id"]: i for i in json.loads((child / "instances.json").read_text())}
        keyed = {}
        for row in map(json.loads, (child / "results.jsonl").read_text().splitlines()):
            key = row["instance_id"], row["budget"]
            assert key not in keyed
            keyed[key] = row
            assert 1 <= row["folds"] <= row["budget"]
            assert row["proposal_policy"] == job["policy"] and row["method"] == "energy"
            observations.append(
                Observation(
                    row["instance_id"],
                    row["component"],
                    job["policy"],
                    job["seed"],
                    row["budget"],
                    row["success"],
                    row["disruptive"],
                    row["folds"],
                    row["energy_evaluations"],
                    len(row["repair"]) if row["repair"] is not None else None,
                )
            )
            for pool in row["proposal_stats"]:
                assert pool["uniform"] + pool["guided"] + pool["fallback"] == pool["candidates"]
                for field in ("uniform", "guided", "fallback", "weighted_attempts"):
                    guidance[job["policy"] + "/" + field] += pool[field]
        counters: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
        with (child / "folds.jsonl").open() as stream:
            for line in stream:
                event = json.loads(line)
                total_events += 1
                key = event["instance_id"], event["budget"]
                row = keyed[key]
                instance = instances[event["instance_id"]]
                if event["kind"] == "energy":
                    assert event["phase"] == "scoring"
                    counters[key]["energy_hits" if event["cached"] else "energy_calls"] += 1
                elif event["phase"] == "verification":
                    assert not event["cached"] and row["success"]
                    assert event["structure"] == instance["target"]
                    expected = mutate(instance["damaged"], tuple((i, b) for i, b in row["repair"]))
                    assert event["sequence"] == expected
                    counters[key]["verified"] += 1
                else:
                    assert event["kind"] == "mfe" and event["phase"] == "search"
                    assert all(
                        event["sequence"][i] == instance["damaged"][i] for i in instance["frozen"]
                    )
                    assert (
                        sum(
                            a != b
                            for a, b in zip(event["sequence"], instance["damaged"], strict=True)
                        )
                        <= 3
                    )
                    assert event["fold_index"] <= row["budget"]
                    counters[key]["hits" if event["cached"] else "folds"] += 1
        for key, row in keyed.items():
            assert counters[key]["folds"] == row["folds"]
            assert counters[key]["hits"] == row["cache_hits"]
            assert counters[key]["energy_calls"] == row["energy_evaluations"]
            assert counters[key]["energy_hits"] == row["energy_cache_hits"]
            assert counters[key]["verified"] == int(row["success"])
        for iid, instance in instances.items():
            components[iid] = instance["component"]
            frozen = set(instance["frozen"])
            sequence = instance["damaged"]
            obstructions[iid] = any(
                a in frozen and b in frozen and sequence[a] + sequence[b] not in PAIRS
                for a, b in pairs(instance["target"])
            )
    lookup = {(o.instance_id, o.policy, o.seed, o.budget): o for o in observations}
    expected = (
        plan["originals"]
        * len(plan["policies"])
        * len(plan["proposal_seeds"])
        * len(plan["budgets"])
    )
    assert len(lookup) == len(observations) == expected
    ids = sorted(components)
    assert len(ids) == plan["originals"]
    for iid in ids:
        for policy in plan["policies"]:
            for seed in plan["proposal_seeds"]:
                for budget in plan["budgets"]:
                    assert (iid, policy, seed, budget) in lookup
                    observed = lookup[iid, policy, seed, budget]
                    reference = lookup[iid, "uniform", plan["proposal_seeds"][0], budget]
                    assert observed.component == reference.component
                    assert observed.disruptive == reference.disruptive
    disruptive_ids = [
        iid
        for iid in ids
        if lookup[iid, "uniform", plan["proposal_seeds"][0], plan["budgets"][0]].disruptive
    ]
    populations = {
        "full": ids,
        "disruptive": disruptive_ids,
        "disruptive_nonobstructed": [iid for iid in disruptive_ids if not obstructions[iid]],
    }
    metrics: list[Metric] = []
    for population, selected in populations.items():
        if not selected:
            continue
        groups: dict[str, list[str]] = defaultdict(list)
        for iid in selected:
            groups[components[iid]].append(iid)
        for budget in plan["budgets"]:
            per_seed: list[SeedResult] = []
            for seed in plan["proposal_seeds"]:
                uniform = [lookup[iid, "uniform", seed, budget] for iid in selected]
                mixed = [lookup[iid, "mixed", seed, budget] for iid in selected]
                per_seed.append(
                    SeedResult(
                        seed,
                        sum(o.success for o in uniform),
                        sum(o.success for o in mixed),
                        sum(
                            m.success and not u.success for u, m in zip(uniform, mixed, strict=True)
                        ),
                        sum(
                            u.success and not m.success for u, m in zip(uniform, mixed, strict=True)
                        ),
                    )
                )
            difference = {
                iid: sum(
                    int(lookup[iid, "mixed", seed, budget].success)
                    - int(lookup[iid, "uniform", seed, budget].success)
                    for seed in plan["proposal_seeds"]
                )
                / len(plan["proposal_seeds"])
                for iid in selected
            }
            boot = component_bootstrap(
                difference, components, plan["bootstrap_replicates"], plan["bootstrap_seed"]
            )
            uniform_rate = sum(r.uniform_successes for r in per_seed) / (
                len(selected) * len(per_seed)
            )
            mixed_rate = sum(r.mixed_successes for r in per_seed) / (len(selected) * len(per_seed))
            metrics.append(
                Metric(
                    population,
                    len(selected),
                    len(groups),
                    budget,
                    uniform_rate,
                    mixed_rate,
                    mixed_rate - uniform_rate,
                    (boot[int(0.025 * (len(boot) - 1))], boot[int(0.975 * (len(boot) - 1))]),
                    tuple(per_seed),
                )
            )
    result: dict[str, object] = {
        "originals": len(ids),
        "components": len(set(components.values())),
        "disruptive": len(disruptive_ids),
        "frozen_pair_obstructions": sum(obstructions.values()),
        "records": len(observations),
        "trace_events": total_events,
        "search_folds": sum(o.folds for o in observations),
        "verified_success_records": sum(o.success for o in observations),
        "all_artifacts_and_counters_verified": True,
        "proposal_statistics": dict(guidance),
        "metrics": [asdict(m) for m in metrics],
        "repair_size_distributions": {
            f"{policy}/{budget}": dict(
                Counter(
                    o.repair_size
                    for o in observations
                    if o.policy == policy and o.budget == budget and o.success
                )
            )
            for policy in plan["policies"]
            for budget in plan["budgets"]
        },
    }
    (output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "| Population | Folds | Uniform | Mixed | Difference, pp | Component 95% interval, pp |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for m in metrics:
        low, high = m.component_bootstrap_ci
        lines.append(
            f"| {m.population} | {m.budget} | {100 * m.uniform_rate:.1f}% | "
            f"{100 * m.mixed_rate:.1f}% | {100 * m.difference:+.1f} | "
            f"[{100 * low:+.1f}, {100 * high:+.1f}] |"
        )
    lines += [
        "",
        "Intervals resample full components and preserve original weighting.",
        "They are conditional on three frozen proposal seeds; no held-out inference is claimed.",
    ]
    (output / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return result


def summarize(run: Path) -> Path:
    output = (
        run / "analysis" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "status.json").write_text(json.dumps({"status": "running"}) + "\n")
    (output / "config.json").write_text(json.dumps({"source_run": str(run)}, indent=2) + "\n")
    shutil.copyfile(Path(__file__), output / "source.py")
    print(f"Analysis directory: {output}", flush=True)
    with (output / "console.log").open("w", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                analyze(run, output)
                (output / "artifacts.sha256.json").write_text(
                    json.dumps(
                        {
                            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in output.iterdir()
                            if p.is_file() and p.name not in ("status.json", "console.log")
                        },
                        indent=2,
                    )
                    + "\n"
                )
                (output / "status.json").write_text(json.dumps({"status": "completed"}) + "\n")
            except BaseException as error:
                traceback.print_exc(file=log)
                (output / "status.json").write_text(
                    json.dumps({"status": "failed", "error": repr(error)}) + "\n"
                )
                raise
    print((output / "tables.md").read_text(), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    summarize(args.directory.resolve())
