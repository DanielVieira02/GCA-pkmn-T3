from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from enums.types import PokemonType
from classes.move import Move


STAT_NAMES = ("hp", "attack", "defense", "sp_attack", "sp_defense", "speed")

# Every Pokémon is treated as level 50, with 31 IVs, 0 EVs, and a neutral
# (Serious) nature. Under those assumptions the Gen 3+ stat formulas reduce to:
#     HP        = base_hp + 75
#     non-HP    = base_stat + 20
LEVEL = 50


@dataclass(frozen=True, slots=True)
class StatBlock:
    """Six-stat bundle: HP / Atk / Def / SpA / SpD / Spe."""

    hp: int = 0
    attack: int = 0
    defense: int = 0
    sp_attack: int = 0
    sp_defense: int = 0
    speed: int = 0

    def __getitem__(self, stat: str) -> int:
        return getattr(self, stat)

    @property
    def total(self) -> int:
        return sum(getattr(self, s) for s in STAT_NAMES)

    def as_dict(self) -> dict[str, int]:
        return {s: getattr(self, s) for s in STAT_NAMES}

    # Immutable: copies can share the same object.
    def __copy__(self) -> StatBlock:
        return self

    def __deepcopy__(self, memo: dict) -> StatBlock:
        return self


@dataclass(slots=True)
class Pokemon:
    """A Pokémon with its identity, base stats, and live battle state.

    Attributes
    ----------
    name           : Species / display name.
    pokedex_number : National Dex number.
    types          : One or two PokemonType members.
    base_stats     : Species base stats (0-255 each).
    moves          : Up to 4 Move objects.
    current_hp     : Remaining HP; defaults to max_hp on construction.
    status         : Persistent status ("burn", "poison", "paralysis",
                     "sleep", "freeze"), or None.
    """

    name: str
    pokedex_number: int
    types: tuple[PokemonType, ...]
    base_stats: StatBlock
    moves: list[Move] = field(default_factory=list)
    current_hp: Optional[int] = None
    status: Optional[str] = None
    # Level-50 stats, derived from base_stats once (see ``stats``).
    _stats: StatBlock = field(init=False, repr=False, compare=False)

    # ---- validation ------------------------------------------------------

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        self.name = self.name.strip()

        if self.pokedex_number < 1:
            raise ValueError(f"pokedex_number must be >= 1, got {self.pokedex_number}")

        # Coerce types from strings, then validate cardinality.
        self.types = tuple(
            t if isinstance(t, PokemonType) else PokemonType(t) for t in self.types
        )
        if not 1 <= len(self.types) <= 2:
            raise ValueError(f"{self.name}: must have 1 or 2 types")

        for s in STAT_NAMES:
            if not 0 <= getattr(self.base_stats, s) <= 255:
                raise ValueError(f"base {s} must be 0-255, got {getattr(self.base_stats, s)}")

        if len(self.moves) > 4:
            raise ValueError(f"{self.name}: a Pokémon knows at most 4 moves")

        self._stats = self._compute_stats()

        if self.current_hp is None:
            self.current_hp = self.max_hp
        if not 0 <= self.current_hp <= self.max_hp:
            raise ValueError(f"current_hp must be 0-{self.max_hp}, got {self.current_hp}")

    # ---- stat calculation ------------------------------------------------

    @property
    def max_hp(self) -> int:
        return self.base_stats.hp + 75

    @property
    def stats(self) -> StatBlock:
        """Level-50 stats with 31 IVs, 0 EVs, and a neutral nature.

        Computed once when the Pokémon is created (base stats don't change
        in battle). Call ``refresh_stats()`` after replacing ``base_stats``.
        """
        return self._stats

    def refresh_stats(self) -> None:
        """Recompute ``stats`` after ``base_stats`` was replaced."""
        self._stats = self._compute_stats()

    def _compute_stats(self) -> StatBlock:
        b = self.base_stats
        return StatBlock(
            hp=b.hp + 75,
            attack=b.attack + 20,
            defense=b.defense + 20,
            sp_attack=b.sp_attack + 20,
            sp_defense=b.sp_defense + 20,
            speed=b.speed + 20,
        )

    # ---- battle state ----------------------------------------------------

    @property
    def is_fainted(self) -> bool:
        return self.current_hp == 0

    @property
    def hp_fraction(self) -> float:
        return self.current_hp / self.max_hp

    def heal(self, amount: int) -> int:
        """Restore HP, clamped at max_hp. Returns the amount actually healed."""
        healed = min(max(amount, 0), self.max_hp - self.current_hp)
        self.current_hp += healed
        return healed

    def __deepcopy__(self, memo: dict) -> Pokemon:
        """Copy only what changes in battle (HP, status, moves' PP).

        Name, types, base stats and computed stats are immutable and shared.
        Much cheaper than the generic deepcopy, which the battle engine and
        the agents' simulations call constantly.
        """
        new = object.__new__(Pokemon)
        memo[id(self)] = new
        new.name = self.name
        new.pokedex_number = self.pokedex_number
        new.types = self.types
        new.base_stats = self.base_stats
        new._stats = self._stats
        new.current_hp = self.current_hp
        new.status = self.status
        new.moves = [move.__copy__() for move in self.moves]
        return new

    def restore(self) -> None:
        """Fully heal: max HP, no status condition, every move's PP back to
        its maximum. Move objects are replaced, never changed in place, so
        moves shared with other Pokémon are not affected."""
        self.current_hp = self.max_hp
        self.status = None
        self.moves = [move.restored() for move in self.moves]

    def take_damage(self, amount: int) -> int:
        """Reduce HP, clamped at 0. Returns the damage actually taken."""
        dealt = min(max(amount, 0), self.current_hp)
        self.current_hp -= dealt
        return dealt

    # ---- type helpers ----------------------------------------------------

    def has_type(self, t: PokemonType) -> bool:
        return t in self.types

    # ---- serialization ---------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "pokedex_number": self.pokedex_number,
            "types": [t.value for t in self.types],
            "base_stats": self.base_stats.as_dict(),
            "level": LEVEL,
            "stats": self.stats.as_dict(),
            "moves": [m.to_dict() for m in self.moves],
            "current_hp": self.current_hp,
            "max_hp": self.max_hp,
            "status": self.status,
        }

    def __str__(self) -> str:
        types_str = "/".join(t.value for t in self.types)
        status = f" [{self.status}]" if self.status else ""
        return (
            f"#{self.pokedex_number:04d} {self.name} [{types_str}] "
            f"Lv.{LEVEL} · {self.current_hp}/{self.max_hp} HP{status}"
        )