"""A record of everything that happened during one battle turn.

A ``TurnLog`` holds both players' chosen actions and an ordered list of the
events those actions produced: switches, moves (with hit/miss, damage, recoil
and stat-stage changes), faints, and the forced replacements that follow a
faint. Events are recorded by the turn resolver while it applies the outcome
that was actually sampled, so nothing here is guessed from HP/PP differences.

Players are identified as ``"p1"`` (the ``my_side`` of
``resolve_turn``) and ``"p2"`` (the ``opp_side``).

The turn resolver builds one ``TurnLog`` per possible outcome with
``add_event``; ``str(turn_log)`` gives a readable summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Literal, Optional, Union

from classes.trainer_action import TrainerAction


Player = Literal["p1", "p2"]

def other_player(player: Player) -> Player:
    return "p2" if player == "p1" else "p1"


class MoveResult(str, Enum):
    """How a chosen move turned out."""

    HIT     = "hit"      # connected (damaging or status)
    MISS    = "miss"     # failed the accuracy check
    IMMUNE  = "immune"   # connected, but the target's typing blocks it
    FAILED  = "failed"   # illegal slot or no PP left: nothing happened
    SKIPPED = "skipped"  # the user fainted before it could move


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class StageChange:
    """A stat-stage change that was actually applied.

    ``stages`` is the real delta after clamping to ±6, so it can be ``0``
    when the stat was already maxed out.
    """

    player: Player
    pokemon: str
    stat: str
    stages: int

    def to_dict(self) -> dict:
        return {"player": self.player, "pokemon": self.pokemon,
                "stat": self.stat, "stages": self.stages}

    @classmethod
    def from_dict(cls, data: dict) -> StageChange:
        return cls(data["player"], data["pokemon"], data["stat"], data["stages"])

    def __str__(self) -> str:
        if self.stages == 0:
            return f"{self.pokemon}'s {self.stat} won't go any further"
        verb = "rose" if self.stages > 0 else "fell"
        return f"{self.pokemon}'s {self.stat} {verb} by {abs(self.stages)}"


@dataclass(frozen=True, slots=True)
class SwitchEvent:
    """A Pokémon entering the field.

    ``forced`` is ``False`` for a switch the trainer chose as their action,
    and ``True`` for the replacement sent in after the active one fainted.
    """

    player: Player
    from_pokemon: Optional[str]  # None when the previous one had fainted
    to_pokemon: str
    hp: int
    max_hp: int
    forced: bool = False
    to_index: Optional[int] = None  # team slot of the incoming Pokémon

    kind = "switch"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "player": self.player,
                "from_pokemon": self.from_pokemon, "to_pokemon": self.to_pokemon,
                "hp": self.hp, "max_hp": self.max_hp, "forced": self.forced,
                "to_index": self.to_index}

    @classmethod
    def from_dict(cls, data: dict) -> SwitchEvent:
        return cls(
            player=data["player"], from_pokemon=data["from_pokemon"],
            to_pokemon=data["to_pokemon"], hp=data["hp"], max_hp=data["max_hp"],
            forced=data.get("forced", False), to_index=data.get("to_index"),
        )

    def __str__(self) -> str:
        if self.forced or self.from_pokemon is None:
            return f"{self.player} sent out {self.to_pokemon}"
        return f"{self.player} switched {self.from_pokemon} out for {self.to_pokemon}"


@dataclass(frozen=True, slots=True)
class MoveEvent:
    """One Pokémon's attempt to use a move this turn.

    ``move_index`` is the move slot, or ``-1`` for Struggle. ``damage`` is the
    HP the target actually lost (clamped to its remaining HP), ``recoil`` the
    HP the user lost (Struggle only). ``effectiveness`` is the type-chart
    multiplier for damaging moves that connected, ``None`` otherwise.
    """

    player: Player
    attacker: str
    defender: str
    move_index: int
    move_name: str
    result: MoveResult
    damage: int = 0
    defender_hp: int = 0
    defender_max_hp: int = 0
    recoil: int = 0
    attacker_hp: int = 0
    attacker_max_hp: int = 0
    effectiveness: Optional[Fraction] = None
    stage_changes: tuple[StageChange, ...] = ()

    kind = "move"

    @property
    def is_struggle(self) -> bool:
        return self.move_index == -1

    @property
    def landed(self) -> bool:
        return self.result is MoveResult.HIT

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "player": self.player,
            "attacker": self.attacker, "defender": self.defender,
            "move_index": self.move_index, "move_name": self.move_name,
            "result": self.result.value,
            "damage": self.damage,
            "defender_hp": self.defender_hp, "defender_max_hp": self.defender_max_hp,
            "recoil": self.recoil,
            "attacker_hp": self.attacker_hp, "attacker_max_hp": self.attacker_max_hp,
            "effectiveness": (
                None if self.effectiveness is None else float(self.effectiveness)
            ),
            "stage_changes": [c.to_dict() for c in self.stage_changes],
        }

    @classmethod
    def from_dict(cls, data: dict) -> MoveEvent:
        effectiveness = data.get("effectiveness")
        return cls(
            player=data["player"], attacker=data["attacker"],
            defender=data["defender"], move_index=data["move_index"],
            move_name=data["move_name"], result=MoveResult(data["result"]),
            damage=data.get("damage", 0),
            defender_hp=data.get("defender_hp", 0),
            defender_max_hp=data.get("defender_max_hp", 0),
            recoil=data.get("recoil", 0),
            attacker_hp=data.get("attacker_hp", 0),
            attacker_max_hp=data.get("attacker_max_hp", 0),
            # Saved as a float; type-chart products (0.25, 0.5, 2, ...) are
            # exact binary fractions, so this restores them exactly.
            effectiveness=None if effectiveness is None else Fraction(effectiveness),
            stage_changes=tuple(StageChange.from_dict(c) for c in data.get("stage_changes", ())),
        )

    def __str__(self) -> str:
        if self.result is MoveResult.SKIPPED:
            return f"{self.attacker} fainted before it could use {self.move_name}"
        if self.result is MoveResult.FAILED:
            return f"{self.attacker} tried {self.move_name}, but nothing happened"

        parts = [f"{self.attacker} used {self.move_name}"]
        if self.result is MoveResult.MISS:
            parts.append(f"it missed {self.defender}")
        elif self.result is MoveResult.IMMUNE:
            parts.append(f"it doesn't affect {self.defender}")
        else:
            if self.damage > 0:
                note = ""
                if self.effectiveness is not None and self.effectiveness > 1:
                    note = " (super effective)"
                elif self.effectiveness is not None and self.effectiveness < 1:
                    note = " (not very effective)"
                parts.append(
                    f"{self.defender} took {self.damage} damage{note}, "
                    f"{self.defender_hp}/{self.defender_max_hp} HP left"
                )
            if self.recoil > 0:
                parts.append(f"{self.attacker} took {self.recoil} recoil")
            parts.extend(str(c) for c in self.stage_changes)
        return "; ".join(parts)


@dataclass(frozen=True, slots=True)
class FaintEvent:
    player: Player
    pokemon: str

    kind = "faint"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "player": self.player, "pokemon": self.pokemon}

    @classmethod
    def from_dict(cls, data: dict) -> FaintEvent:
        return cls(data["player"], data["pokemon"])

    def __str__(self) -> str:
        return f"{self.pokemon} ({self.player}) fainted"


TurnEvent = Union[SwitchEvent, MoveEvent, FaintEvent]


def event_from_dict(data: dict) -> TurnEvent:
    """An event from its ``to_dict`` form (dispatches on ``"kind"``)."""
    kinds = {"switch": SwitchEvent, "move": MoveEvent, "faint": FaintEvent}
    try:
        event_class = kinds[data["kind"]]
    except KeyError:
        raise ValueError(f"unknown event kind: {data.get('kind')!r}") from None
    return event_class.from_dict(data)


# ---------------------------------------------------------------------------
# The turn
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TurnLog:
    """Everything that happened in one turn, in the order it happened.

    Attributes
    ----------
    turn        : Turn number, starting at 1.
    p1_action   : The action player 1 chose.
    p2_action   : The action player 2 chose.
    events      : Switches, moves and faints, in chronological order. A
                  replacement after a faint is its own (replacement) turn.
    probability : Probability of this exact outcome given both actions
                  (the weight of the branch the battle sampled).
    """

    turn: int
    p1_action: TrainerAction
    p2_action: TrainerAction
    events: list[TurnEvent] = field(default_factory=list)
    probability: Fraction = Fraction(1)

    # ---- queries ---------------------------------------------------------

    def action_of(self, player: Player) -> TrainerAction:
        return self.p1_action if player == "p1" else self.p2_action

    def events_of(self, player: Player) -> list[TurnEvent]:
        """Events caused by ``player`` (their switch, move, replacement) or
        happening to their Pokémon (a faint)."""
        return [e for e in self.events if e.player == player]

    @property
    def moves(self) -> list[MoveEvent]:
        """Move events in execution order."""
        return [e for e in self.events if isinstance(e, MoveEvent)]

    def move_of(self, player: Player) -> Optional[MoveEvent]:
        return next((m for m in self.moves if m.player == player), None)

    @property
    def switches(self) -> list[SwitchEvent]:
        return [e for e in self.events if isinstance(e, SwitchEvent)]

    @property
    def faints(self) -> list[FaintEvent]:
        return [e for e in self.events if isinstance(e, FaintEvent)]

    @property
    def is_replacement(self) -> bool:
        """A turn spent sending in a replacement after a faint (one side
        switches in, the other WAITs, or both replace): no move phase."""
        return self.p1_action.is_wait or self.p2_action.is_wait or any(
            s.forced for s in self.switches
        )

    @property
    def first_mover(self) -> Optional[Player]:
        """Who acted first in the move phase (``None`` if nobody attacked)."""
        moves = self.moves
        return moves[0].player if moves else None

    def damage_dealt_by(self, player: Player) -> int:
        """HP ``player``'s move took from the opponent this turn."""
        return sum(m.damage for m in self.moves if m.player == player)

    # ---- building --------------------------------------------------------

    def add_event(self, event: TurnEvent) -> TurnLog:
        """Append ``event`` as the latest thing that happened this turn.
        Returns ``self``, so calls can be chained."""
        if not isinstance(event, (SwitchEvent, MoveEvent, FaintEvent)):
            raise TypeError(f"not a TurnEvent: {event!r}")
        self.events.append(event)
        return self

    def copy(self) -> TurnLog:
        """An independent log with the same events so far (events are
        immutable, so they are shared; the list is not)."""
        return TurnLog(
            self.turn, self.p1_action, self.p2_action,
            list(self.events), self.probability,
        )

    # ---- output ----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "turn": self.turn,
            "p1_action": self.p1_action.to_dict(),
            "p2_action": self.p2_action.to_dict(),
            "events": [e.to_dict() for e in self.events],
            "probability": float(self.probability),
        }

    @classmethod
    def from_dict(cls, data: dict) -> TurnLog:
        """The inverse of ``to_dict`` (the probability comes back as the
        closest small fraction to the saved float)."""
        return cls(
            turn=data["turn"],
            p1_action=TrainerAction.from_dict(data["p1_action"]),
            p2_action=TrainerAction.from_dict(data["p2_action"]),
            events=[event_from_dict(e) for e in data["events"]],
            probability=Fraction(data.get("probability", 1)).limit_denominator(10**9),
        )

    def __str__(self) -> str:
        kind = " (replacement)" if self.is_replacement else ""
        lines = [f"Turn {self.turn}{kind}: p1 {self.p1_action}, p2 {self.p2_action}"]
        lines.extend(f"  - {e}" for e in self.events)
        return "\n".join(lines)
