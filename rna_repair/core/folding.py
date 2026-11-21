from dataclasses import dataclass

import RNA


@dataclass(frozen=True)
class Fold:
    structure: str
    energy: float


def model() -> RNA.md:
    settings = RNA.md()
    settings.temperature = 37.0
    settings.dangles = 2
    settings.salt = 1.021
    settings.noLP = 0
    settings.noGU = 0
    settings.noGUclosure = 0
    settings.min_loop_size = 3
    settings.gquad = 0
    settings.circ = 0
    settings.energy_set = 0
    settings.special_hp = 1
    return settings


def fold(sequence: str) -> Fold:
    structure, energy = RNA.fold_compound(sequence, model(), RNA.OPTION_MFE).mfe()
    return Fold(str(structure), float(energy))
