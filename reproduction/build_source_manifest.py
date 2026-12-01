"""Pin regenerated source files for the repository's partition materializer."""

import hashlib
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "source_pool": (
        "reproduction/pipeline/complete_source_pool.csv",
        "58eec975a351ded562e0c3956e871ff71bedf8287f3970cbbc8d9dd5fe010b11",
    ),
    "component_map": (
        "reproduction/pipeline/full_component_map.csv",
        "795a4d17dc120380e206a5b2681cc40e06656fa94426f08c43015165b225e337",
    ),
    "frozen_problem": (
        "reproduction/pipeline/frozen_problem.json",
        "183422b2bcc49e21097bdded5b99a6c6baa2edbe66584273b588cbb98d109ae9",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dataset.json")
    args = parser.parse_args()
    manifest: dict[str, object] = {"schema_version": 1}
    for name, (relative, expected) in SOURCES.items():
        source = ROOT / relative
        observed = hashlib.sha256(source.read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"Unexpected {name} checksum: {observed}")
        manifest[name] = {"path": relative, "sha256": observed}
        print(f"verified {name}: {observed}")
    output = args.output
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
