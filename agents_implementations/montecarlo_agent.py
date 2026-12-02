from __future__ import annotations

import copy
import random
from typing import Optional

from classes.field_side import FieldSide
from classes.player_agent import PlayerAgent
from classes.trainer_action import TrainerAction

from battle_system.turn_resolver import resolve_turn


class MonteCarloAgent(PlayerAgent):
    """Monte Carlo base agent.

    Uses ``resolve_turn`` to enumerate the outcome distribution and samples
    from it *weighted by probability*, so the simulation is statistically
    faithful to the resolver's model. The extension points remain
    ``evaluate`` and ``_random_action``.
    """

    def __init__(
        self,
        field_side: FieldSide,
        n_rollouts: int = 10,
        max_turns: int = 40,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(field_side)
        if n_rollouts < 1:
            raise ValueError("n_rollouts must be >= 1")
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.n_rollouts = n_rollouts
        self.max_turns = max_turns
        self._rng = random.Random(seed)

    # ---- main entry ------------------------------------------------------

    def choose_action(self, opponent: FieldSide) -> TrainerAction:
        actions = self.available_actions()
        if not actions:
            raise RuntimeError(f"{type(self).__name__}: no legal actions")

        best_action = actions[0]
        best_reward = float("-inf")

        for action in actions:
            total = 0.0
            for _ in range(self.n_rollouts):
                total += self._rollout(action, opponent)
            avg = total / self.n_rollouts
            if avg > best_reward:
                best_reward = avg
                best_action = action

        return best_action

    # ---- one rollout -----------------------------------------------------

    def _rollout(
        self,
        first_action: TrainerAction,
        opponent: FieldSide,
    ) -> float:
        my_side = copy.deepcopy(self.field_side)
        opp_side = copy.deepcopy(opponent)

        my_action: TrainerAction = first_action
        for _ in range(self.max_turns):
            opp_action = self._random_action(opp_side)
            outcomes = resolve_turn(my_side, opp_side, my_action, opp_action)
            if not outcomes:
                break

            # Weighted sample — distributions from resolve_turn sum to 1.
            my_side, opp_side, _ = self._rng.choices(
                outcomes,
                weights=[p for _, _, p in outcomes],
                k=1,
            )[0]

            my_side = self._auto_replace(my_side)
            opp_side = self._auto_replace(opp_side)

            if self._is_terminal(my_side, opp_side):
                break
            my_action = self._random_action(my_side)

        return self.evaluate(my_side, opp_side)

    # ---- helpers ---------------------------------------------------------

    def _random_action(self, side: FieldSide) -> TrainerAction:
        actions = side.available_actions()
        if not actions:
            return TrainerAction.struggle()
        return self._rng.choice(actions)

    @staticmethod
    def _auto_replace(side: FieldSide) -> FieldSide:
        if side.active_index >= 0 and not side.active.is_fainted:
            return side
        for i, p in enumerate(side.pokemon):
            if not p.is_fainted:
                side.active_index = i
                side.stat_stages.reset()
                return side
        return side

    @staticmethod
    def _is_terminal(my_side: FieldSide, opp_side: FieldSide) -> bool:
        return not my_side.has_any_conscious or not opp_side.has_any_conscious

    # ---- extension hook --------------------------------------------------

    def evaluate(self, my_side: FieldSide, opp_side: FieldSide) -> float:
        def hp_frac(side: FieldSide) -> float:
            total = sum(p.max_hp for p in side.pokemon)
            return (
                sum(p.current_hp for p in side.pokemon) / total if total else 0.0
            )

        def alive(side: FieldSide) -> int:
            return sum(1 for p in side.pokemon if not p.is_fainted)

        return (
            hp_frac(my_side) - hp_frac(opp_side)
            + 0.5 * (alive(my_side) - alive(opp_side))
        )