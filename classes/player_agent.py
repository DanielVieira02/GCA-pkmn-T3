from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from classes.field_side import FieldSide           # previous step
from classes.trainer_action import TrainerAction   # previous step


class PlayerAgent(ABC):
    """Base class for anything that plays a Pokémon battle on one side.

    A ``PlayerAgent`` owns exactly one ``FieldSide`` — its own half of
    the battlefield — and, each turn, chooses one ``TrainerAction`` given
    a view of the opponent's side.

    Subclasses implement :meth:`choose_action`. The base class provides
    :attr:`field_side` (settable so you can attach the side after
    construction, e.g. when teams are dealt by the battle loop) and
    :meth:`available_actions`, which forwards to ``field_side`` so agents
    don't have to know that method's name or signature.
    """

    def __init__(self, field_side: FieldSide) -> None:
        if field_side is None:
            raise ValueError("PlayerAgent requires a FieldSide")
        self._field_side = field_side

    # ---- own side --------------------------------------------------------

    @property
    def field_side(self) -> FieldSide:
        """This agent's half of the battlefield."""
        return self._field_side

    @field_side.setter
    def field_side(self, value: FieldSide) -> None:
        if value is None:
            raise ValueError("field_side cannot be None")
        self._field_side = value

    # ---- the move --------------------------------------------------------

    @abstractmethod
    def choose_action(self, opponent: FieldSide) -> TrainerAction:
        """Choose this turn's action given the opponent's side.

        Parameters
        ----------
        opponent : The other player's ``FieldSide``. Agents should treat
                   this as read-only — it belongs to the opposing agent.

        Returns
        -------
        A ``TrainerAction``. Implementations are expected to return one
        of ``self.available_actions()``; the base class does not enforce
        this, because some agents (e.g. search-based ones) may construct
        an action from scratch and the battle loop is responsible for
        rejecting illegal choices.
        """
        raise NotImplementedError

    # ---- convenience -----------------------------------------------------

    def available_actions(
        self, opponent: Optional[FieldSide] = None,
    ) -> list[TrainerAction]:
        """Legal actions for this agent this turn.

        Thin forwarder to ``self.field_side.available_actions(opponent)``.
        Pass the opponent's side so replacement turns are handled: a switch
        list when this agent must replace a fainted Pokémon, ``[WAIT]``
        when the opponent must.
        """
        return self._field_side.available_actions(opponent)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(field_side={self._field_side!r})"