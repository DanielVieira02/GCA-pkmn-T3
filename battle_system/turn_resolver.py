from __future__ import annotations

import copy
from fractions import Fraction
from typing import Optional

from battle_system.damage_calc import calculate_damage, hit_chance
from classes.field_side import FieldSide
from classes.move import Move, MoveCategory
from classes.trainer_action import TrainerAction


# An outcome: (my_side, opp_side, probability). The three probabilities
# in any call to resolve_turn sum to exactly Fraction(1).


def _stage_multipliers(
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move: Move,
) -> tuple[Fraction, Fraction]:
    if move.category is MoveCategory.PHYSICAL:
        return (
            attacker_side.stat_stages.multiplier("attack"),
            defender_side.stat_stages.multiplier("defense"),
        )
    return (
        attacker_side.stat_stages.multiplier("sp_attack"),
        defender_side.stat_stages.multiplier("sp_defense"),
    )


def _apply_switch(side: FieldSide, index: Optional[int]) -> None:
    if index is None:
        return
    if not 0 <= index < len(side.pokemon):
        return
    if side.pokemon[index].is_fainted or index == side.active_index:
        return
    side.active_index = index
    side.stat_stages.reset()


def _move_priority(side: FieldSide, move_index: Optional[int]) -> int:
    if move_index is None or move_index == -1 or side.active_index < 0:
        return 0
    if not 0 <= move_index < len(side.active.moves):
        return 0
    return side.active.moves[move_index].priority


def _active_speed(side: FieldSide) -> int:
    if side.active_index < 0:
        return 0
    return side.active.stats.speed


def _apply_move_outcomes(
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move_index: int,
) -> list[tuple[FieldSide, FieldSide, Fraction]]:
    """Return every ``(attacker_side, defender_side, prob)`` after the move.

    Branches on accuracy and stat procs. Probabilities are ``Fraction`` and
    are exact — no float rounding accumulates across branches. The sum of
    the returned probabilities is ``Fraction(1)``.
    """
    # --- Struggle (deterministic) -----------------------------------------
    if move_index == -1:
        new_a = copy.deepcopy(attacker_side)
        new_d = copy.deepcopy(defender_side)
        base = max(1, new_a.active.stats.attack // 4)
        new_d.active.take_damage(base)
        new_a.active.take_damage(max(1, new_a.active.max_hp // 4))
        return [(new_a, new_d, Fraction(1))]

    # --- invalid / out-of-PP no-op ----------------------------------------
    if not 0 <= move_index < len(attacker_side.active.moves):
        return [(copy.deepcopy(attacker_side),
                 copy.deepcopy(defender_side), Fraction(1))]

    move = attacker_side.active.moves[move_index]
    if move.pp <= 0:
        return [(copy.deepcopy(attacker_side),
                 copy.deepcopy(defender_side), Fraction(1))]

    hit_prob = hit_chance(
        move,
        attacker_side.stat_stages.accuracy,
        defender_side.stat_stages.evasion,
    )

    outcomes: list[tuple[FieldSide, FieldSide, Fraction]] = []

    # --- miss branch -------------------------------------------------------
    if hit_prob < 1:
        new_a = copy.deepcopy(attacker_side)
        new_d = copy.deepcopy(defender_side)
        object.__setattr__(new_a.active.moves[move_index], "pp", move.pp - 1)
        outcomes.append((new_a, new_d, 1 - hit_prob))

    if hit_prob == 0:
        return outcomes

    # --- deterministic damage on hit --------------------------------------
    if move.category is not MoveCategory.STATUS:
        atk_mult, df_mult = _stage_multipliers(attacker_side, defender_side, move)
        damage = calculate_damage(
            attacker_side.active, defender_side.active, move_index,
            reflect=defender_side.reflect,
            light_screen=defender_side.light_screen,
            attack_multiplier=atk_mult,
            defense_multiplier=df_mult,
        )
    else:
        damage = 0

    # --- stat-proc branches: (changes_to_apply, probability) --------------
    stat_branches: list[tuple[list, Fraction]] = [([], Fraction(1))]
    for change in move.stat_changes:
        if change.chance <= 0:
            continue  # never fires
        if change.chance >= 100:
            stat_branches = [(b + [change], p) for b, p in stat_branches]
        else:
            proc = Fraction(change.chance, 100)
            no_proc = 1 - proc
            new_branches: list[tuple[list, Fraction]] = []
            for b, p in stat_branches:
                new_branches.append((b + [change], p * proc))
                new_branches.append((b, p * no_proc))
            stat_branches = new_branches

    # --- hit branches: accuracy × stat-proc probability -------------------
    for stat_list, stat_prob in stat_branches:
        new_a = copy.deepcopy(attacker_side)
        new_d = copy.deepcopy(defender_side)
        object.__setattr__(new_a.active.moves[move_index], "pp", move.pp - 1)
        if damage > 0:
            new_d.active.take_damage(damage)
        for change in stat_list:
            target_side = new_a if change.target == "user" else new_d
            target_side.stat_stages.bump(change.stat, change.stages)
        outcomes.append((new_a, new_d, hit_prob * stat_prob))

    return outcomes


def resolve_turn(
    my_side: FieldSide,
    opp_side: FieldSide,
    my_action: TrainerAction,
    opp_action: TrainerAction,
) -> list[tuple[FieldSide, FieldSide, Fraction]]:
    """Return every possible post-turn state, with its probability.

    Returns
    -------
    A list of ``(my_side, opp_side, probability)`` triples. Probabilities
    are exact ``Fraction`` values and sum to ``Fraction(1)``. Each
    ``FieldSide`` is an independent deep copy; the inputs are never
    mutated.

    Probability sources
    -------------------
    * **Speed ties** — if both actions are attacks with equal priority and
      equal speed, each ordering is enumerated and gets ``1/2``. Otherwise
      the single ordering gets ``1``.
    * **Accuracy** — miss gets ``1 - hit_prob``, hit gets ``hit_prob``.
      Branches with probability ``0`` are omitted entirely.
    * **Stat procs** — each ``StatChange`` with ``0 < chance < 100``
      contributes a ``chance/100`` / ``1 - chance/100`` split. Multiple
      procs multiply independently within a hit branch.

    Fainted sides at the end of the turn carry ``active_index = -1``;
    callers should resolve the replacement before calling again.
    """
    my  = copy.deepcopy(my_side)
    opp = copy.deepcopy(opp_side)

    # --- switches resolve first (deterministic) ---------------------------
    if my_action.is_switch:
        _apply_switch(my, my_action.index)
    if opp_action.is_switch:
        _apply_switch(opp, opp_action.index)

    # --- move queue --------------------------------------------------------
    queue: list[tuple[str, int]] = []
    if my_action.is_attack:
        queue.append(("my", my_action.index))
    if opp_action.is_attack:
        queue.append(("opp", opp_action.index))

    def sort_key(entry: tuple[str, int]) -> tuple[int, int]:
        who, idx = entry
        side = my if who == "my" else opp
        return (_move_priority(side, idx), _active_speed(side))

    queue.sort(key=sort_key, reverse=True)

    # --- orderings (one, or two on a speed tie) ---------------------------
    orderings: list[tuple[tuple[str, int], ...]] = [tuple(queue)]
    for i in range(len(queue) - 1):
        if sort_key(queue[i]) == sort_key(queue[i + 1]):
            swapped = queue.copy()
            swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
            candidate = tuple(swapped)
            if candidate not in orderings:
                orderings.append(candidate)

    ordering_prob = Fraction(1, len(orderings))

    # --- walk every (ordering × branch) path ------------------------------
    results: list[tuple[FieldSide, FieldSide, Fraction]] = []

    def walk(
        ordering: tuple[tuple[str, int], ...],
        pos: int,
        my_state: FieldSide,
        opp_state: FieldSide,
        prob: Fraction,
    ) -> None:
        if prob == 0:
            return
        if pos >= len(ordering):
            if my_state.active_index >= 0 and my_state.active.is_fainted:
                my_state.active_index = -1
            if opp_state.active_index >= 0 and opp_state.active.is_fainted:
                opp_state.active_index = -1
            results.append((my_state, opp_state, prob))
            return

        who, idx = ordering[pos]
        attacker = my_state if who == "my" else opp_state
        defender = opp_state if who == "my" else my_state

        if attacker.active_index < 0 or attacker.active.is_fainted:
            walk(ordering, pos + 1, my_state, opp_state, prob)
            return

        for new_a, new_d, branch_prob in _apply_move_outcomes(attacker, defender, idx):
            if who == "my":
                walk(ordering, pos + 1, new_a, new_d, prob * branch_prob)
            else:
                walk(ordering, pos + 1, new_d, new_a, prob * branch_prob)

    for ordering in orderings:
        walk(ordering, 0, my, opp, ordering_prob)

    return results