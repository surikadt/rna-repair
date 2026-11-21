import math
from dataclasses import astuple, dataclass

from rna_repair.core.heuristics import Ranking
from rna_repair.core.problem import Edits

FEATURE_NAMES = (
    "killed_gained_pairs",
    "covered_lost_positions",
    "focus_distance",
    "target_energy",
    "reference_gap",
    "gap_valid",
)


@dataclass(frozen=True)
class EnergyFeatures:
    killed_gained_pairs: int
    covered_lost_positions: int
    focus_distance: int
    target_energy: int
    reference_gap: int
    gap_valid: int

    def values(self) -> tuple[int, ...]:
        return (
            self.killed_gained_pairs,
            self.covered_lost_positions,
            self.focus_distance,
            self.target_energy,
            self.reference_gap,
            self.gap_valid,
        )

    def energy_key(self, edits: Edits) -> tuple[int, int, float, int, int, Edits]:
        return (
            -self.killed_gained_pairs,
            -self.covered_lost_positions,
            self.reference_gap if self.gap_valid else -math.inf,
            self.target_energy,
            self.focus_distance,
            edits,
        )


def extract(ranking: Ranking, edits: Edits) -> EnergyFeatures:
    killed, covered, gap, energy, distance, _ = ranking.energy(edits)
    valid = int(killed == 0)
    result = EnergyFeatures(-killed, -covered, distance, energy, int(gap) if valid else 0, valid)
    if not all(math.isfinite(value) for value in astuple(result)):
        raise ValueError("Nonfinite scoring feature")
    return result
