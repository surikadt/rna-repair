import gzip
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from rna_repair.core.candidate_pools import checksum
from rna_repair.core.heuristics import Result


def check_replay(master: Path) -> dict[str, object]:
    config = json.loads((master / "config.json").read_text())
    if config["reservation"] != "train" or config["replay"] is None:
        raise ValueError("Replay comparison is train-only and must be prepared explicitly")
    registry = json.loads((master / "registry.json").read_text())
    rows = [json.loads(s) for s in (master / "results.jsonl").read_text().splitlines()]
    selected = {r["instance_id"] for r in rows}
    checked_fields = [f.name for f in fields(Result) if not f.name.endswith("_seconds")]
    checked_records = 0
    checked_traces = 0
    checked_frames = 0
    maximum_probability_difference = 0.0
    shard_for_id = {}
    for name in json.loads((master / "completed-shards.json").read_text()):
        shard = master / name
        for iid in json.loads((shard / "config.json").read_text())["ids"]:
            shard_for_id[iid] = shard
    for method in config["methods"]:
        source = Path(registry["methods"][method]["source"])
        manifest = json.loads((source / "artifacts.sha256.json").read_text())
        if checksum(source / "results.jsonl") != manifest["results.jsonl"]:
            raise ValueError("Changed replay reference results")
        old = {
            (r["instance_id"], r["seed"], r["budget"]): r
            for r in map(json.loads, (source / "results.jsonl").read_text().splitlines())
            if r["method"] == method and r["instance_id"] in selected
        }
        current = [r for r in rows if r["method"] == method]
        if len(old) != len(current):
            raise ValueError("Replay comparison grid differs")
        for r in current:
            reference = old[r["instance_id"], r["seed"], r["budget"]]
            if {n: r[n] for n in checked_fields} != {n: reference[n] for n in checked_fields}:
                raise ValueError(f"Changed replay result: {method} {r['instance_id']}")
            checked_records += 1
        for iid in sorted(selected):
            sequence_id = iid.removeprefix("A:m3:")
            for seed in config["proposal_seeds"]:
                for kind in ("folds", "scores"):
                    name = f"{kind}-{sequence_id}-{seed}-{method}.jsonl.gz"
                    if checksum(source / name) != manifest[name]:
                        raise ValueError("Changed replay reference trace")
                    with (
                        gzip.open(source / name, "rt") as old_stream,
                        gzip.open(shard_for_id[iid] / name, "rt") as new_stream,
                    ):
                        for a, b in zip(old_stream, new_stream, strict=True):
                            expected, actual = json.loads(a), json.loads(b)
                            if kind == "scores":
                                left = np.asarray(expected.pop("scores"))
                                right = np.asarray(actual.pop("scores"))
                                if left.shape != right.shape or not np.allclose(
                                    left, right, rtol=1e-7, atol=1e-9
                                ):
                                    raise ValueError("Changed replay probabilities")
                                if left.size:
                                    maximum_probability_difference = max(
                                        maximum_probability_difference,
                                        float(np.max(np.abs(left - right))),
                                    )
                                checked_frames += 1
                            if expected != actual:
                                raise ValueError(f"Changed replay {kind}: {method} {iid}")
                    checked_traces += 1
    return {
        "records_identical_except_timing": checked_records,
        "trace_files_checked": checked_traces,
        "score_frames_checked": checked_frames,
        "maximum_probability_difference": maximum_probability_difference,
        "fresh_replay_audit_mfe_calls": 0,
    }
