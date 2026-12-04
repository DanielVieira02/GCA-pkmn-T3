from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

from classes.trainer_action import TrainerAction
from classes.pokemon import Pokemon          # from the previous step
from enums.types import PokemonType # (used indirectly via Pokemon)


# Stat-stage multiplier tables (Gen 3+).
# Regular stats: (2+N)/2 for N >= 0, 2/(2-N) for N < 0.
# Accuracy/evasion: (3+N)/3 for N >= 0, 3/(3-N) for N < 0.
_REGULAR_MULTIPLIERS = {
    -6: Fraction(2, 8), -5: Fraction(2, 7), -4: Fraction(2, 6),
    -3: Fraction(2, 5), -2: Fraction(2, 4), -1: Fraction(2, 3),
     0: Fraction(1, 1),
    +1: Fraction(3, 2), +2: Fraction(4, 2), +3: Fraction(5, 2),
    +4: Fraction(6, 2), +5: Fraction(7, 2), +6: Fraction(8, 2),
}
_ACCURACY_MULTIPLIERS = {
    -6: Fraction(3, 9), -5: Fraction(3, 8), -4: Fraction(3, 7),
    -3: Fraction(3, 6), -2: Fraction(3, 5), -1: Fraction(3, 4),
     0: Fraction(1, 1),
    +1: Fraction(4, 3), +2: Fraction(5, 3), +3: Fraction(6, 3),
    +4: Fraction(7, 3), +5: Fraction(8, 3), +6: Fraction(9, 3),
}

STAGE_NAMES = (
    "attack", "defense", "sp_attack", "sp_defense", "speed",
    "accuracy", "evasion",
)


@dataclass(slots=True)
class StatStages:
    """In-battle stat stages (-6..+6) from moves like Swords Dance / Growl.

    Accuracy and evasion are included for completeness; they use a
    different multiplier table, which `multiplier()` handles transparently.
    """

    attack: int = 0
    defense: int = 0
    sp_attack: int = 0
    sp_defense: int = 0
    speed: int = 0
    accuracy: int = 0
    evasion: int = 0

    def __post_init__(self) -> None:
        for s in STAGE_NAMES:
            self._check(s, getattr(self, s))

    @staticmethod
    def _check(stat: str, value: int) -> None:
        if stat not in STAGE_NAMES:
            raise KeyError(f"unknown stat: {stat!r}")
        if not -6 <= value <= 6:
            raise ValueError(f"{stat} stage must be -6..+6, got {value}")

    def __getitem__(self, stat: str) -> int:
        return getattr(self, stat)

    def __setitem__(self, stat: str, value: int) -> None:
        self._check(stat, value)
        setattr(self, stat, value)

    def bump(self, stat: str, delta: int) -> int:
        """Apply a stage change, clamped to ±6. Returns the actual delta."""
        old = self[stat]
        new = max(-6, min(6, old + delta))
        setattr(self, stat, new)
        return new - old

    def multiplier(self, stat: str) -> Fraction:
        """Multiplier for `stat` from its current stage."""
        table = (
            _ACCURACY_MULTIPLIERS if stat in ("accuracy", "evasion")
            else _REGULAR_MULTIPLIERS
        )
        return table[self[stat]]

    def reset(self) -> None:
        for s in STAGE_NAMES:
            setattr(self, s, 0)

    def __deepcopy__(self, memo: dict) -> StatStages:
        new = object.__new__(StatStages)
        new.attack = self.attack
        new.defense = self.defense
        new.sp_attack = self.sp_attack
        new.sp_defense = self.sp_defense
        new.speed = self.speed
        new.accuracy = self.accuracy
        new.evasion = self.evasion
        return new

    def as_dict(self) -> dict[str, int]:
        return {s: getattr(self, s) for s in STAGE_NAMES}


@dataclass(slots=True)
class FieldSide:
    """One player's half of the battlefield.

    Attributes
    ----------
    pokemon      : The player's team (1-6 Pokémon).
    active_index : Index into `pokemon` of the currently active Pokémon.
    stat_stages  : In-battle stat stages for the active Pokémon
                   (reset on switch, per in-game rules).
    reflect      : How many turns of Reflect are left on this side.
    light_screen : How many of turns of Light Screen are left on this side.
    """

    pokemon: list[Pokemon]
    active_index: int = 0
    stat_stages: StatStages = field(default_factory=StatStages)
    reflect: int = 0
    light_screen: int = 0

    def __deepcopy__(self, memo: dict) -> FieldSide:
        """Independent copy of the side (Pokémon, stages, screens), built
        directly instead of through the generic deepcopy: the battle engine
        copies sides on every simulated turn, so this is its hottest path."""
        new = object.__new__(FieldSide)
        memo[id(self)] = new
        new.pokemon = [p.__deepcopy__(memo) for p in self.pokemon]
        new.active_index = self.active_index
        new.stat_stages = self.stat_stages.__deepcopy__(memo)
        new.reflect = self.reflect
        new.light_screen = self.light_screen
        return new

    def clone(self) -> FieldSide:
        """Same as ``copy.deepcopy(side)``."""
        return self.__deepcopy__({})

    def __post_init__(self) -> None:
        if not 1 <= len(self.pokemon) <= 6:
            raise ValueError(f"team must have 1-6 Pokémon, got {len(self.pokemon)}")
        if not 0 <= self.active_index < len(self.pokemon):
            raise ValueError(
                f"active_index must be 0-{len(self.pokemon) - 1}, "
                f"got {self.active_index}"
            )

    # ---- team ------------------------------------------------------------

    @property
    def active(self) -> Pokemon:
        return self.pokemon[self.active_index]

    @property
    def has_any_conscious(self) -> bool:
        return any(not p.is_fainted for p in self.pokemon)

    @property
    def needs_replacement(self) -> bool:
        """True after the active Pokémon fainted (``active_index == -1``)
        while a healthy one is still left to send in."""
        return self.active_index < 0 and self.has_any_conscious

    def switch_in(self, index: int) -> Pokemon:
        """Switch to team member at `index`; resets the incoming
        Pokémon's stat stages (as in-game). Screens persist."""
        if not 0 <= index < len(self.pokemon):
            raise IndexError(f"index {index} out of range")
        target = self.pokemon[index]
        if target.is_fainted:
            raise ValueError(f"cannot switch in fainted Pokémon: {target.name}")
        self.active_index = index
        self.stat_stages.reset()
        return target

    # ---- screens ---------------------------------------------------------

    def physical_damage_multiplier(self, is_doubles: bool = False) -> Fraction:
        """Reflect: halves physical damage in singles, 2/3 in doubles."""
        if self.reflect == 0:
            return Fraction(1, 1)
        return Fraction(2, 3) if is_doubles else Fraction(1, 2)

    def special_damage_multiplier(self, is_doubles: bool = False) -> Fraction:
        """Light Screen: halves special damage in singles, 2/3 in doubles."""
        if self.light_screen == 0:
            return Fraction(1, 1)
        return Fraction(2, 3) if is_doubles else Fraction(1, 2)

    def available_actions(
        self, opponent: Optional[FieldSide] = None,
    ) -> list[TrainerAction]:
        """Enumerate every TrainerAction this side can take this turn.

        Replacement turn (after a faint)
            If this side's active Pokémon fainted (``active_index == -1``),
            the only choices are switches to its healthy Pokémon. If instead
            the *opponent* must replace (pass ``opponent`` to detect it),
            the only choice is ``[TrainerAction.wait()]``. When both fainted,
            both sides choose a switch.

        Normal turn
            Attack: one action per move slot whose PP is still above 0. If
            every move is out of PP (or the Pokémon has no moves), a single
            Struggle action (``TrainerAction.struggle()``) instead.
            Switch: one action per team member that is neither the active
            Pokémon nor fainted.

        Returns an empty list when this side has nobody left to send in.
        """
        if self.active_index < 0:
            return [
                TrainerAction.switch(i)
                for i, p in enumerate(self.pokemon) if not p.is_fainted
            ]
        if opponent is not None and opponent.active_index < 0:
            return [TrainerAction.wait()]

        actions: list[TrainerAction] = []
        active = self.active

        if not active.is_fainted:
            usable_moves = [i for i, mv in enumerate(active.moves) if mv.pp > 0]
            if usable_moves:
                actions.extend(TrainerAction.attack(i) for i in usable_moves)
            else:
                actions.append(TrainerAction.struggle())

        for i, p in enumerate(self.pokemon):
            if i != self.active_index and not p.is_fainted:
                actions.append(TrainerAction.switch(i))

        return actions

    # ---- serialization ---------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "pokemon": [p.to_dict() for p in self.pokemon],
            "active_index": self.active_index,
            "stat_stages": self.stat_stages.as_dict(),
            "reflect": self.reflect,
            "light_screen": self.light_screen,
        }

    def __str__(self) -> str:
        screens = []
        if self.reflect > 0:
            screens.append("Reflect")
        if self.light_screen > 0:
            screens.append("Light Screen")
        screens_str = f" [{' + '.join(screens)}]" if screens else ""
        a = self.active
        return (
            f"{len(self.pokemon)} Pokémon · active: {a.name} "
            f"({a.current_hp}/{a.max_hp} HP){screens_str}"
        )

    def reset_to_battle_start(self) -> None:
        """Put this side back as it was before the battle, in place.

        Every Pokémon is fully healed (HP, status and PP, see
        ``Pokemon.restore``) and every field condition is cleared: stat
        stages, Reflect and Light Screen. The first team member is sent
        out again (``active_index = 0``), also undoing a pending
        replacement after a faint (``active_index = -1``).
        """
        for pokemon in self.pokemon:
            pokemon.restore()
        self.active_index = 0
        self.stat_stages.reset()
        self.reflect = 0
        self.light_screen = 0