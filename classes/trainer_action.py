from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ActionType(str, Enum):
    ATTACK = "Attack"
    SWITCH = "Switch"
    WAIT   = "Wait"


@dataclass(frozen=True, slots=True)
class TrainerAction:
    """A single action chosen by a trainer for one turn.

    For ATTACK, ``index`` is the move slot, or ``-1`` to mean Struggle.
    For SWITCH, ``index`` is the team slot.
    For WAIT, ``index`` must be ``None``.
    """

    type: ActionType
    index: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.type, ActionType):
            object.__setattr__(self, "type", ActionType(self.type))

        if self.type is ActionType.WAIT:
            if self.index is not None:
                raise ValueError("Wait action must not have an index")
            return

        if self.index is None:
            raise ValueError(f"{self.type.value} action requires an index")
        if not isinstance(self.index, int) or isinstance(self.index, bool):
            raise ValueError(
                f"index must be an int, got {type(self.index).__name__}"
            )

        # Attack accepts -1 as the Struggle sentinel; Switch does not.
        min_index = -1 if self.type is ActionType.ATTACK else 0
        if self.index < min_index:
            raise ValueError(
                f"{self.type.value} index must be >= {min_index}, got {self.index}"
            )

    # ---- constructors ----------------------------------------------------

    @classmethod
    def attack(cls, move_index: int) -> TrainerAction:
        return cls(ActionType.ATTACK, move_index)

    @classmethod
    def struggle(cls) -> TrainerAction:
        """Use Struggle (all moves are out of PP)."""
        return cls(ActionType.ATTACK, -1)

    @classmethod
    def switch(cls, pokemon_index: int) -> TrainerAction:
        return cls(ActionType.SWITCH, pokemon_index)

    @classmethod
    def wait(cls) -> TrainerAction:
        return cls(ActionType.WAIT)

    # ---- helpers ---------------------------------------------------------

    @property
    def is_attack(self) -> bool:
        return self.type is ActionType.ATTACK

    @property
    def is_switch(self) -> bool:
        return self.type is ActionType.SWITCH

    @property
    def is_wait(self) -> bool:
        return self.type is ActionType.WAIT

    @property
    def is_struggle(self) -> bool:
        return self.type is ActionType.ATTACK and self.index == -1

    def to_dict(self) -> dict:
        return {"type": self.type.value, "index": self.index}

    @classmethod
    def from_dict(cls, data: dict) -> TrainerAction:
        """The inverse of ``to_dict``."""
        return cls(ActionType(data["type"]), data.get("index"))

    # Immutable: copies can share the same object.
    def __copy__(self) -> TrainerAction:
        return self

    def __deepcopy__(self, memo: dict) -> TrainerAction:
        return self

    def __str__(self) -> str:
        if self.type is ActionType.WAIT:
            return "Wait"
        if self.is_struggle:
            return "Attack(Struggle)"
        return f"{self.type.value}({self.index})"