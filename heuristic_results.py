import argparse
import contextlib
import gzip
import hashlib
import json
import shutil
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import TypedDict, cast
from uuid import uuid4

from problem import PAIRS, mutate, pairs
from proposal_results import component_bootstrap


class PublicInstance(TypedDict):
    id: str
    sequence_id: str
    component: str
    damaged: str
    target: str
    frozen: list[int]


@dataclass(frozen=True)
class Observation:
    instance_id: str
    component: str
    method: str
    seed: int
    budget: int
    success: bool
    disruptive: bool
    folds: int
    energy_calls: int
    wall_seconds: float
    repair_size: int | None


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interval(
    values: dict[str, float], components: dict[str, str], replicates: int, seed: int
) -> tuple[float, float]:
    samples = component_bootstrap(values, components, replicates, seed)
    return samples[int(0.025 * (len(samples) - 1))], samples[int(0.975 * (len(samples) - 1))]


def analyze(run: Path, output: Path) -> None:
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("Study must be complete")
    appended_logs = []
    for name, expected in json.loads((run / "artifacts.sha256.json").read_text()).items():
        actual = checksum(run / name)
        if actual == expected:
            continue
        if name == "launcher.log":
            content = (run / name).read_bytes()
            digest = hashlib.sha256()
            prefix_bytes = 0
            for line in content.splitlines(keepends=True):
                digest.update(line)
                prefix_bytes += len(line)
                if digest.hexdigest() == expected:
                    appended_logs.append(
                        {
                            "name": name,
                            "verified_prefix_bytes": prefix_bytes,
                            "appended_bytes": len(content) - prefix_bytes,
                            "recorded_prefix_sha256": expected,
                            "current_sha256": actual,
                        }
                    )
                    break
            else:
                raise ValueError("Launcher log's recorded prefix changed")
        else:
            raise ValueError(f"Changed master artifact: {name}")
    plan = json.loads((run / "plan.json").read_text())
    assert plan["version"] == "heuristic-study-v1"
    jobs = [json.loads(line) for line in (run / "child-results.jsonl").read_text().splitlines()]
    assert len(jobs) == len(plan["jobs"])
    assert {(j["method"], j["seed"]) for j in jobs} == {
        (j["method"], j["seed"]) for j in plan["jobs"]
    }
    observations: list[Observation] = []
    instances: dict[str, PublicInstance] = {}
    total_events = 0
    for index, job in enumerate(jobs):
        child = Path(job["path"])
        assert json.loads((child / "status.json").read_text())["status"] == "completed"
        assert checksum(child / "artifacts.sha256.json") == job["artifact_manifest_sha256"]
        for name, expected in json.loads((child / "artifacts.sha256.json").read_text()).items():
            assert checksum(child / name) == expected, (child, name)
        config = json.loads((child / "config.json").read_text())
        assert config["methods"] == [job["method"]]
        assert config["budgets"] == plan["budgets"]
        assert config["seed"] == job["seed"]
        assert config["limit"] == plan["originals"]
        assert config["max_edits"] == plan["maximum_repairs"] == 3
        assert config["pool_size"] == plan["pool_size"]
        assert config["proposal_policy"] == job["policy"] == "uniform"
        assert config["compress_trace"]
        assert checksum(child / "input.csv") == plan["input_sha256"]
        assert checksum(child / "dataset-manifest.json") == plan["dataset_manifest_sha256"]
        validation = json.loads((child / "dataset-validation.json").read_text())
        assert validation["checked_instances"] == plan["originals"]
        assert validation["source_sha256"] == plan["source_sha256"]
        current = {
            i["id"]: i
            for i in cast(list[PublicInstance], json.loads((child / "instances.json").read_text()))
        }
        if instances:
            assert current == instances
        else:
            instances = current
            assert {i["sequence_id"] for i in instances.values()} == set(
                plan["cohort_sequence_ids"]
            )
            assert len(instances) == plan["originals"]
        keyed = {}
        for line in (child / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["instance_id"], row["budget"]
            assert key not in keyed
            keyed[key] = row
            assert row["method"] == job["method"] and row["proposal_policy"] == "uniform"
            assert row["component"] == instances[row["instance_id"]]["component"]
            assert 1 <= row["folds"] <= row["budget"]
            assert row["success"] == (row["repair"] is not None)
            if row["repair"] is not None:
                edits = row["repair"]
                instance = instances[row["instance_id"]]
                assert len(edits) <= 3 and len({i for i, _ in edits}) == len(edits)
                assert all(i not in instance["frozen"] for i, _ in edits)
                assert all(instance["damaged"][i] != b for i, b in edits)
            observations.append(
                Observation(
                    row["instance_id"],
                    row["component"],
                    job["method"],
                    job["seed"],
                    row["budget"],
                    row["success"],
                    row["disruptive"],
                    row["folds"],
                    row["energy_evaluations"],
                    row["wall_seconds"],
                    len(row["repair"]) if row["repair"] is not None else None,
                )
            )
        assert len(keyed) == plan["originals"] * len(plan["budgets"])
        counters: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
        with gzip.open(child / "folds.jsonl.gz", "rt") as trace:
            for line in trace:
                event = json.loads(line)
                total_events += 1
                key = event["instance_id"], event["budget"]
                row = keyed[key]
                instance = instances[event["instance_id"]]
                assert event["method"] == job["method"]
                if event["kind"] == "energy":
                    assert event["phase"] == "scoring"
                    counters[key]["energy_hits" if event["cached"] else "energy_calls"] += 1
                elif event["phase"] == "verification":
                    assert event["kind"] == "mfe" and not event["cached"] and row["success"]
                    assert event["structure"] == instance["target"]
                    expected_sequence = mutate(
                        instance["damaged"], tuple((i, b) for i, b in row["repair"])
                    )
                    assert event["sequence"] == expected_sequence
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
                    assert event["fold_index"] <= event["allocation"] <= row["budget"]
                    counters[key]["hits" if event["cached"] else "folds"] += 1
                    if event["sequence"] == instance["damaged"]:
                        assert row["disruptive"] == (event["structure"] != instance["target"])
        for key, row in keyed.items():
            for observed, field in (
                ("folds", "folds"),
                ("hits", "cache_hits"),
                ("energy_calls", "energy_evaluations"),
                ("energy_hits", "energy_cache_hits"),
                ("verified", "success"),
            ):
                assert counters[key][observed] == row[field], (job, key, observed)
        print(f"Verified child {index + 1}/{len(jobs)}: {job['method']}/{job['seed']}", flush=True)
    lookup = {(o.instance_id, o.method, o.seed, o.budget): o for o in observations}
    ids = sorted(instances)
    methods = plan["methods"]
    seeds = plan["proposal_seeds"]
    budgets = plan["budgets"]
    assert len(lookup) == len(observations) == len(ids) * len(methods) * len(seeds) * len(budgets)
    components = {iid: instances[iid]["component"] for iid in ids}
    reference = {iid: lookup[iid, methods[0], seeds[0], budgets[0]] for iid in ids}
    for iid in ids:
        for method in methods:
            for seed in seeds:
                for budget in budgets:
                    assert lookup[iid, method, seed, budget].disruptive == reference[iid].disruptive
    obstructions = {
        iid: any(
            a in instances[iid]["frozen"]
            and b in instances[iid]["frozen"]
            and instances[iid]["damaged"][a] + instances[iid]["damaged"][b] not in PAIRS
            for a, b in pairs(instances[iid]["target"])
        )
        for iid in ids
    }
    disruptive = [iid for iid in ids if reference[iid].disruptive]
    populations = {
        "raw": ids,
        "disruptive": disruptive,
        "disruptive_nonobstructed": [iid for iid in disruptive if not obstructions[iid]],
    }
    populations.update(
        {
            f"length_{low}_{high}": [
                iid for iid in disruptive if low <= len(instances[iid]["damaged"]) <= high
            ]
            for low, high in plan["length_bins"]
        }
    )
    populations.update(
        {
            f"paired_fraction_{low}_{high}": [
                iid
                for iid in disruptive
                if low
                <= 2 * len(pairs(instances[iid]["target"])) / len(instances[iid]["target"])
                < high
            ]
            for low, high in plan["paired_fraction_bins"]
        }
    )
    metrics = []
    differences = []
    for population, selected in populations.items():
        if not selected:
            continue
        for budget in budgets:
            rates = {}
            for method in methods:
                rates[method] = {
                    iid: sum(lookup[iid, method, seed, budget].success for seed in seeds)
                    / len(seeds)
                    for iid in selected
                }
                rows = [lookup[iid, method, seed, budget] for iid in selected for seed in seeds]
                metrics.append(
                    {
                        "population": population,
                        "originals": len(selected),
                        "components": len({components[iid] for iid in selected}),
                        "method": method,
                        "budget": budget,
                        "success_rate": sum(rates[method].values()) / len(selected),
                        "component_bootstrap_ci": interval(
                            rates[method],
                            components,
                            plan["bootstrap_replicates"],
                            plan["bootstrap_seed"],
                        )
                        if population == "disruptive"
                        else None,
                        "per_seed_successes": {
                            str(seed): sum(
                                lookup[iid, method, seed, budget].success for iid in selected
                            )
                            for seed in seeds
                        },
                        "mean_search_folds": sum(r.folds for r in rows) / len(rows),
                        "total_search_folds": sum(r.folds for r in rows),
                        "total_energy_calls": sum(r.energy_calls for r in rows),
                        "mean_wall_seconds_under_contention": sum(r.wall_seconds for r in rows)
                        / len(rows),
                        "successful_witness_sizes": dict(
                            Counter(r.repair_size for r in rows if r.success)
                        ),
                    }
                )
            if population == "disruptive":
                for first, second in combinations(methods, 2):
                    values = {iid: rates[second][iid] - rates[first][iid] for iid in selected}
                    differences.append(
                        {
                            "first": first,
                            "second": second,
                            "budget": budget,
                            "difference_second_minus_first": sum(values.values()) / len(selected),
                            "component_bootstrap_ci": interval(
                                values,
                                components,
                                plan["bootstrap_replicates"],
                                plan["bootstrap_seed"],
                            ),
                            "paired_seed_wins": sum(
                                lookup[iid, second, seed, budget].success
                                and not lookup[iid, first, seed, budget].success
                                for iid in selected
                                for seed in seeds
                            ),
                            "paired_seed_losses": sum(
                                lookup[iid, first, seed, budget].success
                                and not lookup[iid, second, seed, budget].success
                                for iid in selected
                                for seed in seeds
                            ),
                        }
                    )
                print(f"Completed component uncertainty for budget {budget}", flush=True)
    result = {
        "originals": len(ids),
        "components": len(set(components.values())),
        "disruptive": len(disruptive),
        "frozen_pair_obstructions": sum(obstructions.values()),
        "records": len(observations),
        "trace_events": total_events,
        "search_folds": sum(o.folds for o in observations),
        "verified_success_records": sum(o.success for o in observations),
        "offline_original_validation_folds": len(ids) * len(jobs),
        "all_artifacts_and_counters_verified": True,
        "append_only_launcher_log_validation": appended_logs,
        "metrics": metrics,
        "paired_differences": differences,
        "interpretation": (
            "Training-pool development study; intervals conditional on three seeds; "
            "pairwise and subgroup results descriptive, not multiplicity-adjusted."
        ),
    }
    (output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "observations.jsonl").open("w") as stream:
        for row in observations:
            stream.write(json.dumps(asdict(row)) + "\n")
    lines = [
        f"{len(ids)} originals; {len(disruptive)} disruptive; "
        f"{len(set(components.values()))} full components.",
        "",
        "| Method | Budget | Mean success | Component 95% interval |",
        "| --- | ---: | ---: | --- |",
    ]
    for metric in metrics:
        if metric["population"] == "disruptive":
            low, high = metric["component_bootstrap_ci"]
            lines.append(
                f"| {metric['method']} | {metric['budget']} | "
                f"{100 * metric['success_rate']:.2f}% | [{100 * low:.2f}%, {100 * high:.2f}%] |"
            )
    lines += [
        "",
        "Paired differences against energy (method minus energy), percentage points:",
        "",
        "| Method | Budget | Difference | Component 95% interval |",
        "| --- | ---: | ---: | --- |",
    ]
    for difference in differences:
        if "energy" not in (difference["first"], difference["second"]):
            continue
        sign = -1 if difference["second"] == "energy" else 1
        method = difference["first"] if sign == -1 else difference["second"]
        low, high = difference["component_bootstrap_ci"]
        low, high = (low, high) if sign == 1 else (-high, -low)
        lines.append(
            f"| {method} | {difference['budget']} | "
            f"{100 * sign * difference['difference_second_minus_first']:+.2f} | "
            f"[{100 * low:+.2f}, {100 * high:+.2f}] |"
        )
    lines += [
        "",
        "Development results; 512 is secondary. Intervals condition on the three fixed seeds.",
        "Component bootstrap preserves original weighting. Multiple comparisons are descriptive.",
        "Wall times include logging and concurrent CPU contention. "
        "Witness sizes are not optimality labels.",
    ]
    (output / "tables.md").write_text("\n".join(lines) + "\n")


def summarize(run: Path) -> Path:
    output = (
        run / "analysis" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "status.json").write_text(json.dumps({"status": "running"}) + "\n")
    (output / "config.json").write_text(json.dumps({"source_run": str(run)}) + "\n")
    shutil.copyfile(Path(__file__), output / "source.py")
    shutil.copyfile(Path(__file__).with_name("proposal_results.py"), output / "bootstrap-source.py")
    print(f"Analysis directory: {output}", flush=True)
    with (output / "console.log").open("w", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                analyze(run, output)
                (output / "artifacts.sha256.json").write_text(
                    json.dumps(
                        {
                            p.name: checksum(p)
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
