"""Create the original fixed-seed sample index without running pilot folds."""

import collections
import csv
import random
from pathlib import Path
from structure_pairs import pairs

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "data/rfam-official/seed_sequences.csv"


def main() -> None:
    grouped: dict[str, list[tuple[int, str, str, str]]] = collections.defaultdict(list)
    with SOURCE.open() as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            sequence = row["Whole sequence"].upper()
            if set(sequence) - set("ACGU"):
                continue
            annotation = row["Whole structure"]
            if len(sequence) != len(annotation) or len(sequence) != int(row["Whole length"]):
                continue
            try:
                pairs(annotation)
            except ValueError:
                continue
            grouped[sequence].append(
                (line, row["Family"], row["Header"], annotation)
            )
    chosen = random.Random(20261010).sample(sorted(grouped), min(1000, len(grouped)))
    records = [
        {
            "sample_id": f"s{index:04d}",
            "family": family,
            "header": header,
            "source_csv_line": line,
            "sequence": sequence,
            "annotation": annotation,
        }
        for index, sequence in enumerate(chosen)
        for line, family, header, annotation in grouped[sequence]
    ]
    with (ROOT / "sample_records.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("sample_id", "family", "header", "source_csv_line", "sequence", "annotation"),
        )
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row["source_csv_line"]))
    print(f"indexed {len(chosen)} sampled sequences")


if __name__ == "__main__":
    main()
