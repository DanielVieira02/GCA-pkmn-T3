from __future__ import annotations

import copy
import math
import random
from typing import Optional

from classes.field_side import FieldSide
from classes.player_agent import PlayerAgent
from classes.trainer_action import TrainerAction

from battle_system.turn_resolver import resolve_turn_sampled


class MonteCarloAgent(PlayerAgent):
    """Monte Carlo base agent.

    Each rollout plays the turns out with ``resolve_turn_sampled``, which
    rolls accuracy, stat-change chances and speed ties as they happen instead
    of enumerating every outcome. Outcomes come out with the same
    probabilities as ``resolve_turn`` gives them, so the simulation is
    statistically faithful to the resolver's model, at a fraction of the
    cost. The agent's ``rng`` drives those rolls too, so a seeded agent is
    reproducible. The extension points remain ``evaluate`` and
    ``_random_action``.

    Strategies (how the rollout budget is spent):

    * ``"uniform"`` (default): ``n_rollouts`` rollouts for every action.
    * ``"halving"``: successive halving with the same total budget
      (``n_rollouts`` x number of actions). Every action gets a few
      rollouts, the worse half is dropped, and the rest get more, round
      after round, so most rollouts go to the actions that are actually
      in contention.
    """

    STRATEGIES = ("uniform", "halving")

    def __init__(
        self,
        field_side: FieldSide,
        n_rollouts: int = 10,
        max_turns: int = 40,
        seed: Optional[int] = None,
        strategy: str = "uniform",
    ) -> None:
        super().__init__(field_side)
        if n_rollouts < 1:
            raise ValueError("n_rollouts must be >= 1")
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {self.STRATEGIES}, got {strategy!r}")
        self.n_rollouts = n_rollouts
        self.max_turns = max_turns
        self.strategy = strategy
        self._rng = random.Random(seed)

    # ---- main entry ------------------------------------------------------

    def choose_action(self, opponent: FieldSide) -> TrainerAction:
        actions = self.available_actions(opponent)
        if not actions:
            raise RuntimeError(f"{type(self).__name__}: no legal actions")
        if len(actions) == 1:
            # e.g. WAIT while the opponent replaces: nothing to evaluate.
            return actions[0]
        if self.strategy == "halving":
            return self._choose_by_halving(actions, opponent)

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

    def _choose_by_halving(
        self, actions: list[TrainerAction], opponent: FieldSide,
    ) -> TrainerAction:
        """Successive halving over ``actions`` with a total budget of
        ``n_rollouts * len(actions)`` rollouts (same as ``"uniform"``)."""
        budget = self.n_rollouts * len(actions)
        rounds = max(1, math.ceil(math.log2(len(actions))))
        totals = [0.0] * len(actions)
        counts = [0] * len(actions)
        alive = list(range(len(actions)))

        for round_index in range(rounds):
            per_action = max(1, (budget // rounds) // len(alive))
            for i in alive:
                for _ in range(per_action):
                    totals[i] += self._rollout(actions[i], opponent)
                counts[i] += per_action
            if round_index < rounds - 1:
                # Keep the better half (ties: earlier action first).
                alive.sort(key=lambda i: -totals[i] / counts[i])
                alive = sorted(alive[: math.ceil(len(alive) / 2)])

        best = max(alive, key=lambda i: (totals[i] / counts[i], -i))
        return actions[best]

    # ---- one rollout -----------------------------------------------------

    def _rollout(
        self,
        first_action: TrainerAction,
        opponent: FieldSide,
    ) -> float:
        # Copy the real state once; every simulated turn is then played in
        # place on these copies, with float dice rolls (the probability of
        # the path isn't needed here, so exact Fraction bookkeeping is off).
        my_side = copy.deepcopy(self.field_side)
        opp_side = copy.deepcopy(opponent)

        my_action: TrainerAction = first_action
        for _ in range(self.max_turns):
            opp_action = self._random_action(opp_side, my_side)
            # One random outcome, rolled event by event.
            resolve_turn_sampled(
                my_side, opp_side, my_action, opp_action, rng=self._rng,
                in_place=True, exact=False,
            )

            # Faints are handled like in a real battle: the next simulated
            # turn is a replacement turn (random switch vs. WAIT).
            if self._is_terminal(my_side, opp_side):
                break
            my_action = self._random_action(my_side, opp_side)

        return self.evaluate(my_side, opp_side)

    # ---- helpers ---------------------------------------------------------

    def _random_action(self, side: FieldSide, opponent: FieldSide) -> TrainerAction:
        actions = side.available_actions(opponent)
        if not actions:
            return TrainerAction.struggle()
        return self._rng.choice(actions)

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

        def screens_up(side: FieldSide) -> int:
            return min(side.light_screen, 1) + min(side.reflect, 1)

        def stats_change(side: FieldSide) -> float:
            result = 0.0
            for stat in side.stat_stages.as_dict().values():
                result += ((6 + stat) / 6) - 1
            return result
        
        return (
            hp_frac(my_side) - hp_frac(opp_side)
            + 0.5 * (alive(my_side) - alive(opp_side))
            + 0.2 * (stats_change(my_side)) - 0.1 * (stats_change(opp_side))
        )