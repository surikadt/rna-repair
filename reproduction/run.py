"""Rebuild the source pool and materialize the RNA data partitions."""

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPRODUCTION = ROOT / "reproduction"
PIPELINE = REPRODUCTION / "pipeline"
STAGES = (
    "prepare.py",
    "sample_records.py",
    "inventory.py",
    "split_components.py",
    "screen.py",
    "predict_sources.py",
    "group_source.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the commands without running them"
    )
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("Python 3.11 or newer is required")
    uv = shutil.which("uv")
    if uv is None and not args.dry_run:
        parser.error("uv is required: https://docs.astral.sh/uv/")
    uv = uv or "uv"

    steps: list[tuple[Path, list[str]]] = [
        (ROOT, [sys.executable, str(REPRODUCTION / "download_rfam.py")]),
        (ROOT, [uv, "sync", "--locked"]),
    ]
    steps.extend(
        (PIPELINE, [uv, "run", "--project", str(ROOT), "--locked", "python", stage])
        for stage in STAGES
    )
    steps.extend(
        (
            (ROOT, [sys.executable, str(REPRODUCTION / "build_source_manifest.py")]),
            (ROOT, [uv, "run", "--locked", "python", "-m", "rna_repair.core.partitions"]),
        )
    )
    for index, (directory, command) in enumerate(steps, 1):
        print(f"[{index}/{len(steps)}] {directory.relative_to(ROOT) or '.'}: {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=directory, check=True)


if __name__ == "__main__":
    main()
