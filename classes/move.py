from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from enums.types import PokemonType


class MoveCategory(str, Enum):
    PHYSICAL = "Physical"
    SPECIAL  = "Special"
    STATUS   = "Status"


STAGE_NAMES = (
    "attack", "defense", "sp_attack", "sp_defense", "speed",
    "accuracy", "evasion",
)


@dataclass(frozen=True, slots=True)
class StatChange:
    """One stat-stage modification caused by a move.

    Attributes
    ----------
    stat   : One of STAT_NAMES (attack, defense, ..., accuracy, evasion).
    stages : Stage delta, -6..+6.
    target : "user"  — buffs / self-debuffs (Swords Dance, Overheat).
             "target" — debuffs on the defender (Growl, Acid Spray).
    chance : Percentage (1-100) that the change fires once the move hits.
             100 for guaranteed effects (Swords Dance, Overheat);
             lower for proc-based ones (Steel Wing = 10, Crunch = 20).
    """

    stat: str
    stages: int
    target: str
    chance: int = 100

    def __post_init__(self) -> None:
        if self.stat not in STAGE_NAMES:
            raise ValueError(f"unknown stat: {self.stat!r}")
        if not -6 <= self.stages <= 6:
            raise ValueError(f"stages must be -6..+6, got {self.stages}")
        if self.target not in ("user", "target"):
            raise ValueError(f"target must be 'user' or 'target', got {self.target!r}")
        if not 1 <= self.chance <= 100:
            raise ValueError(f"chance must be 1-100, got {self.chance}")


@dataclass(frozen=True, slots=True)
class Move:
    """A Pokémon move.

    Attributes
    ----------
    name         : Display name.
    type         : Elemental type.
    category     : Physical, Special, or Status.
    power        : Base power, or None for status moves.
    accuracy     : Percent accuracy, or None if the move never misses.
    pp           : Base PP before PP Ups.
    priority     : Bracket modifier, -7..+5.
    stat_changes : Stat-stage changes this move causes, on the user and/or
                   the target. Populated for both status and damaging
                   moves — Swords Dance and Overheat both carry entries.
    """

    name: str
    type: PokemonType
    category: MoveCategory
    power: Optional[int] = None
    accuracy: Optional[int] = None
    pp: int = 10
    priority: int = 0
    stat_changes: tuple[StatChange, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())

        if not isinstance(self.type, PokemonType):
            object.__setattr__(self, "type", PokemonType(self.type))
        if not isinstance(self.category, MoveCategory):
            object.__setattr__(self, "category", MoveCategory(self.category))

        if self.power is not None and not (1 <= self.power <= 250):
            raise ValueError(f"power must be 1-250 or None, got {self.power}")
        if self.accuracy is not None and not (1 <= self.accuracy <= 100):
            raise ValueError(f"accuracy must be 1-100 or None, got {self.accuracy}")
        if not (1 <= self.pp <= 40):
            raise ValueError(f"pp must be 1-40, got {self.pp}")
        if not (-7 <= self.priority <= 5):
            raise ValueError(f"priority must be -7..5, got {self.priority}")

        if self.category is MoveCategory.STATUS and self.power is not None:
            raise ValueError(f"{self.name}: status moves cannot have power")
        if self.category is not MoveCategory.STATUS and self.power is None:
            raise ValueError(f"{self.name}: damaging moves require power")

        if not isinstance(self.stat_changes, tuple):
            object.__setattr__(self, "stat_changes", tuple(self.stat_changes))
        for c in self.stat_changes:
            if not isinstance(c, StatChange):
                raise TypeError(
                    f"{self.name}: stat_changes must be StatChange objects"
                )

    @property
    def is_damaging(self) -> bool:
        return self.category is not MoveCategory.STATUS

    @property
    def is_status(self) -> bool:
        return self.category is MoveCategory.STATUS

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.type.value,
            "category": self.category.value,
            "power": self.power,
            "accuracy": self.accuracy,
            "pp": self.pp,
            "priority": self.priority,
            "stat_changes": [
                {"stat": c.stat, "stages": c.stages,
                 "target": c.target, "chance": c.chance}
                for c in self.stat_changes
            ],
        }

    def __str__(self) -> str:
        acc = "—" if self.accuracy is None else f"{self.accuracy}%"
        pwr = "—" if self.power is None else str(self.power)
        return (
            f"{self.name} [{self.type.value} / {self.category.value}] "
            f"Pow {pwr} · Acc {acc} · PP {self.pp}"
        )