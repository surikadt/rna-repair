"""Fetch and verify the exact Rfam 15.1 files used by the source pipeline."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
BASE = "https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/"
FILES = {
    "Rfam.seed.gz": "41f014f4ab5628620935f089b1bb77987ebc162fda7c72bff368a32c9cccabac",
    "Rfam.clanin": "8055b3aec9be36004663b7b7643ea128b906e6c9656266189afd30fc0da34a1d",
    "README": "3644c076ee3420a6b37bd8f7b8759dff408eea64067e4973ac5e0d54ec72a807",
}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", type=Path)
    args = parser.parse_args()
    destination = args.verify_only or ROOT / "data/rfam-official"
    if args.verify_only is None:
        destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = destination / name
        if not target.exists():
            if args.verify_only is not None:
                raise FileNotFoundError(target)
            temporary = target.with_name(name + ".partial")
            with urlopen(BASE + name, timeout=120) as source, temporary.open("wb") as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
            if digest(temporary) != expected:
                raise ValueError(f"Rfam checksum mismatch: {name}")
            temporary.rename(target)
        observed = digest(target)
        if observed != expected:
            raise ValueError(f"Rfam checksum mismatch: {name}: {observed}")
        print(f"verified {name}: {observed}")
    if "Release 15.1" not in (destination / "README").read_text():
        raise ValueError("Rfam README does not identify release 15.1")


if __name__ == "__main__":
    main()
