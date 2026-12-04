from __future__ import annotations

import copy
import random
from fractions import Fraction
from typing import Optional

from battle_system.damage_calc import (
    _type_effectiveness, calculate_damage, hit_chance, hit_chance_float,
)
from classes.field_side import FieldSide
from classes.move import Move, MoveCategory, StatChange
from classes.trainer_action import TrainerAction
from classes.turn_log import (
    FaintEvent, MoveEvent, MoveResult, Player, StageChange, SwitchEvent,
    TurnLog,
)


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


def _apply_switch(side: FieldSide, index: Optional[int]) -> bool:
    """Switch ``side`` to ``index`` if legal. Returns whether it switched."""
    if index is None:
        return False
    if not 0 <= index < len(side.pokemon):
        return False
    if side.pokemon[index].is_fainted or index == side.active_index:
        return False
    side.active_index = index
    side.stat_stages.reset()
    return True


def _move_priority(side: FieldSide, move_index: Optional[int]) -> int:
    if move_index is None or move_index == -1 or side.active_index < 0:
        return 0
    if not 0 <= move_index < len(side.active.moves):
        return 0
    return side.active.moves[move_index].priority


def _active_speed(side: FieldSide) -> int:
    """The active Pokémon's Speed with its stat stage applied (e.g. x2 at
    +2 after Agility, x2/3 at -1 after Scary Face), rounded down."""
    if side.active_index < 0:
        return 0
    multiplier = side.stat_stages.multiplier("speed")
    return side.active.stats.speed * multiplier.numerator // multiplier.denominator


def _move_event(
    player: Player,
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move_index: int,
    move_name: str,
    result: MoveResult,
    **details,
) -> MoveEvent:
    """Build a MoveEvent from the post-move sides."""
    attacker = attacker_side.active
    defender = defender_side.active
    return MoveEvent(
        player=player,
        attacker=attacker.name,
        defender=defender.name,
        move_index=move_index,
        move_name=move_name,
        result=result,
        defender_hp=defender.current_hp,
        defender_max_hp=defender.max_hp,
        attacker_hp=attacker.current_hp,
        attacker_max_hp=attacker.max_hp,
        **details,
    )


# Hard-coded screen moves: move name -> FieldSide counter they set.
_SCREEN_MOVES = {"Reflect": "reflect", "Light Screen": "light_screen"}
SCREEN_TURNS = 5


# A move's random decision: (hit, stat changes that fire, probability).
# For Struggle and moves that can't be used, ``hit`` is irrelevant.
MoveDecision = tuple[bool, tuple[StatChange, ...], Fraction]

# Tells _move_decisions / _roll_move that the move is not random at all.
_CERTAIN: MoveDecision = (True, (), Fraction(1))


def _usable_move(attacker_side: FieldSide, move_index: int) -> Optional[Move]:
    """The move about to be used, or None for Struggle / an invalid slot /
    no PP left (all deterministic)."""
    if move_index == -1 or not 0 <= move_index < len(attacker_side.active.moves):
        return None
    move = attacker_side.active.moves[move_index]
    return move if move.pp > 0 else None


def _move_hit_chance(
    attacker_side: FieldSide, defender_side: FieldSide, move: Move,
) -> Fraction:
    return hit_chance(
        move,
        attacker_side.stat_stages.accuracy,
        defender_side.stat_stages.evasion,
    )


def _move_decisions(
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move_index: int,
) -> list[MoveDecision]:
    """Every random outcome of a move, with exact probabilities summing to 1.

    Accuracy gives a miss (``1 - hit``) and a hit branch; each stat change
    with ``0 < chance < 100`` splits every hit branch into fired / not fired.
    Branches with probability 0 are left out.
    """
    move = _usable_move(attacker_side, move_index)
    if move is None:
        return [_CERTAIN]

    hit_prob = _move_hit_chance(attacker_side, defender_side, move)
    decisions: list[MoveDecision] = []
    if hit_prob < 1:
        decisions.append((False, (), 1 - hit_prob))
    if hit_prob == 0:
        return decisions

    stat_branches: list[tuple[tuple[StatChange, ...], Fraction]] = [((), Fraction(1))]
    for change in move.stat_changes:
        if change.chance <= 0:
            continue  # never fires
        if change.chance >= 100:
            stat_branches = [(b + (change,), p) for b, p in stat_branches]
        else:
            proc = Fraction(change.chance, 100)
            stat_branches = [
                branch
                for b, p in stat_branches
                for branch in ((b + (change,), p * proc), (b, p * (1 - proc)))
            ]

    decisions.extend((True, fired, hit_prob * p) for fired, p in stat_branches)
    return decisions


def _roll_move(
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move_index: int,
    rng,
    exact: bool = True,
) -> MoveDecision:
    """Roll a move's random events one by one (accuracy, then each stat
    change's chance) and return the single decision that came out, with
    its probability. Same distribution as :func:`_move_decisions`.

    ``exact=False`` rolls against float probabilities and returns ``None``
    as the probability: the same rolls (one ``rng.random()`` per event),
    without the cost of ``Fraction`` arithmetic.
    """
    move = _usable_move(attacker_side, move_index)
    if move is None:
        return _CERTAIN

    if not exact:
        hit_prob = hit_chance_float(
            move,
            attacker_side.stat_stages.accuracy,
            defender_side.stat_stages.evasion,
        )
        if not rng.random() < hit_prob:
            return (False, (), None)
        fired_fast: list[StatChange] = []
        for change in move.stat_changes:
            if change.chance >= 100 or (
                change.chance > 0 and rng.random() < change.chance / 100
            ):
                fired_fast.append(change)
        return (True, tuple(fired_fast), None)

    hit_prob = _move_hit_chance(attacker_side, defender_side, move)
    if not rng.random() < hit_prob:
        return (False, (), 1 - hit_prob)

    prob = hit_prob
    fired: list[StatChange] = []
    for change in move.stat_changes:
        if change.chance <= 0:
            continue
        if change.chance >= 100:
            fired.append(change)
            continue
        proc = Fraction(change.chance, 100)
        if rng.random() < proc:
            fired.append(change)
            prob *= proc
        else:
            prob *= 1 - proc
    return (True, tuple(fired), prob)


def _execute_move(
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move_index: int,
    hit: bool,
    fired: tuple[StatChange, ...],
    player: Optional[Player] = None,
) -> Optional[MoveEvent]:
    """Apply one decided move **in place**: PP, damage, recoil, stat changes.

    Returns the MoveEvent when ``player`` is given, else None (fast path).
    """
    trace = player is not None

    # --- Struggle (deterministic) -----------------------------------------
    if move_index == -1:
        base = max(1, attacker_side.active.stats.attack // 4)
        dealt = defender_side.active.take_damage(base)
        recoil = attacker_side.active.take_damage(
            max(1, attacker_side.active.max_hp // 4)
        )
        if not trace:
            return None
        return _move_event(
            player, attacker_side, defender_side, -1, "Struggle", MoveResult.HIT,
            damage=dealt, recoil=recoil,
        )

    # --- invalid slot / out of PP: nothing happens ------------------------
    move = _usable_move(attacker_side, move_index)
    if move is None:
        if not trace:
            return None
        name = (
            attacker_side.active.moves[move_index].name
            if 0 <= move_index < len(attacker_side.active.moves)
            else f"<slot {move_index}>"
        )
        return _move_event(
            player, attacker_side, defender_side, move_index, name, MoveResult.FAILED,
        )

    # Damage depends on the state *before* this move changes anything.
    damage = 0
    effectiveness: Optional[Fraction] = None
    result = MoveResult.HIT
    if hit and move.category is not MoveCategory.STATUS:
        atk_mult, df_mult = _stage_multipliers(attacker_side, defender_side, move)
        damage = calculate_damage(
            attacker_side.active, defender_side.active, move_index,
            reflect=defender_side.reflect,
            light_screen=defender_side.light_screen,
            attack_multiplier=atk_mult,
            defense_multiplier=df_mult,
        )
        effectiveness = _type_effectiveness(move.type, defender_side.active.types)
        if effectiveness == 0:
            result = MoveResult.IMMUNE

    # PP is spent whether it hits or not. Moves are frozen dataclasses, and
    # each side here is the caller's own copy.
    object.__setattr__(attacker_side.active.moves[move_index], "pp", move.pp - 1)

    if not hit:
        if not trace:
            return None
        return _move_event(
            player, attacker_side, defender_side, move_index, move.name,
            MoveResult.MISS,
        )

    dealt = defender_side.active.take_damage(damage) if damage > 0 else 0

    # Reflect / Light Screen: put the screen up on the user's side, unless
    # it is already up (counter != 0), in which case nothing changes.
    screen = _SCREEN_MOVES.get(move.name)
    if screen is not None and getattr(attacker_side, screen) == 0:
        setattr(attacker_side, screen, SCREEN_TURNS)

    applied: list[StageChange] = []
    for change in fired:
        target_side = attacker_side if change.target == "user" else defender_side
        delta = target_side.stat_stages.bump(change.stat, change.stages)
        if trace:
            applied.append(StageChange(
                player=player if change.target == "user" else _other(player),
                pokemon=target_side.active.name,
                stat=change.stat,
                stages=delta,
            ))
    if not trace:
        return None
    return _move_event(
        player, attacker_side, defender_side, move_index, move.name, result,
        damage=dealt, effectiveness=effectiveness, stage_changes=tuple(applied),
    )


def _apply_move_outcomes(
    attacker_side: FieldSide,
    defender_side: FieldSide,
    move_index: int,
    player: Optional[Player] = None,
) -> list[tuple[FieldSide, FieldSide, Fraction, Optional[MoveEvent]]]:
    """Every ``(attacker_side, defender_side, prob, event)`` after the move,
    one per decision from :func:`_move_decisions`, each on its own copies."""
    outcomes = []
    for hit, fired, prob in _move_decisions(attacker_side, defender_side, move_index):
        new_a = copy.deepcopy(attacker_side)
        new_d = copy.deepcopy(defender_side)
        event = _execute_move(new_a, new_d, move_index, hit, fired, player)
        outcomes.append((new_a, new_d, prob, event))
    return outcomes


def _other(player: Player) -> Player:
    return "p2" if player == "p1" else "p1"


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

    Screens: using Reflect / Light Screen sets the user's side counter to 5
    if it is 0 (hard-coded by move name). At the end of every turn that is
    not a replacement turn, both sides' screen counters go down by 1.

    Fainted sides at the end of the turn carry ``active_index = -1``. The
    next call is then a *replacement turn*: that side must choose a SWITCH
    to a healthy Pokémon and the other side must choose WAIT (both switch if
    both fainted). It has no move phase and a single outcome; the switch is
    logged as a forced ``SwitchEvent``. ``FieldSide.available_actions(opponent)``
    returns exactly these choices. Illegal combinations raise ``ValueError``.
    """
    return [
        (my, opp, prob)
        for my, opp, prob, _ in _resolve(
            my_side, opp_side, my_action, opp_action, turn=None,
        )
    ]


def resolve_turn_with_log(
    my_side: FieldSide,
    opp_side: FieldSide,
    my_action: TrainerAction,
    opp_action: TrainerAction,
    turn: int = 1,
) -> list[tuple[FieldSide, FieldSide, Fraction, TurnLog]]:
    """Like :func:`resolve_turn`, plus a :class:`TurnLog` for each outcome.

    Returns ``(my_side, opp_side, probability, turn_log)`` in the same order
    as ``resolve_turn``. Each ``turn_log`` is numbered ``turn``, holds both
    actions (``my_side`` is ``"p1"``), the switches, moves and faints that
    lead to that outcome, and that outcome's ``probability``. Logs are
    independent, so the sampled one can be extended (e.g. with forced
    replacements) without affecting the others.
    """
    return _resolve(my_side, opp_side, my_action, opp_action, turn=turn)


def resolve_turn_sampled(
    my_side: FieldSide,
    opp_side: FieldSide,
    my_action: TrainerAction,
    opp_action: TrainerAction,
    rng=None,
    turn: Optional[int] = None,
    in_place: bool = False,
    exact: bool = True,
) -> tuple[FieldSide, FieldSide, Optional[Fraction], Optional[TurnLog]]:
    """Resolve the turn **without branching**: roll every random event as it
    happens and return the one outcome that came out.

    Speed ties, accuracy and stat-change chances are rolled with ``rng`` (a
    ``random.Random``; default: the ``random`` module), so each outcome comes
    out with exactly the probability :func:`resolve_turn` gives it, but only
    one path is ever simulated: no deep copies per branch, and the cost does
    not grow with the number of possibilities.

    Returns ``(my_side, opp_side, probability, turn_log)``: the same shape as
    one entry of :func:`resolve_turn_with_log`. ``probability`` is that of
    the path that was rolled. ``turn_log`` is built only when ``turn`` is
    given, otherwise it is None. The same replacement-turn rules (and the
    ``ValueError`` checks) apply as in ``resolve_turn``.

    Speed options for simulations (e.g. Monte Carlo rollouts):

    * ``in_place=True`` plays the turn directly on ``my_side`` / ``opp_side``
      (and returns them) instead of on copies. Copy once, then play many
      turns in place.
    * ``exact=False`` rolls against float probabilities and returns ``None``
      as the probability. The rolls are the same, so outcomes are
      distributed the same, but exact ``Fraction`` bookkeeping is skipped.
      It can't be combined with a ``turn`` log, whose probability is exact.

    By default the inputs are never mutated.
    """
    if turn is not None and not exact:
        raise ValueError("a turn log needs exact=True (it records the probability)")
    rng = rng if rng is not None else random
    replacement_turn = _is_replacement_turn(my_side, opp_side)
    my, opp, log, orderings = _start_turn(
        my_side, opp_side, my_action, opp_action, turn, copy_sides=not in_place,
    )

    # Speed tie: pick one ordering, each with equal probability.
    ordering = orderings[rng.randrange(len(orderings))] if len(orderings) > 1 else orderings[0]
    prob = Fraction(1, len(orderings)) if exact else None

    for who, idx in ordering:
        player: Player = "p1" if who == "my" else "p2"
        attacker = my if who == "my" else opp
        defender = opp if who == "my" else my

        if attacker.active_index < 0 or attacker.active.is_fainted:
            if log is not None:
                _log_skipped(log, player, attacker, defender, idx)
            continue

        defender_was_fainted = defender.active.is_fainted
        hit, fired, decision_prob = _roll_move(attacker, defender, idx, rng, exact)
        if exact:
            prob *= decision_prob
        event = _execute_move(
            attacker, defender, idx, hit, fired,
            player if log is not None else None,
        )
        if log is not None:
            log.add_event(event)
            _log_faints(log, player, attacker, defender, defender_was_fainted)

    _end_turn(my, opp, replacement_turn)
    if log is not None:
        log.probability = prob
    return my, opp, prob, log


def _switch_event(player: Player, side: FieldSide, previous: int) -> SwitchEvent:
    """A chosen switch, or a forced replacement when the previous active
    Pokémon had fainted (``previous == -1``)."""
    mon = side.active
    forced = previous < 0
    return SwitchEvent(
        player=player,
        from_pokemon=None if forced else side.pokemon[previous].name,
        forced=forced,
        to_pokemon=mon.name,
        to_index=side.active_index,
        hp=mon.current_hp,
        max_hp=mon.max_hp,
    )


def _validate_actions(
    my_side: FieldSide,
    opp_side: FieldSide,
    my_action: TrainerAction,
    opp_action: TrainerAction,
) -> None:
    """Enforce the replacement-turn rules.

    After a faint, a side with ``active_index == -1`` is in a *replacement
    turn*: it must switch to a healthy Pokémon, and a side that doesn't need
    to replace must WAIT. Outside replacement turns WAIT is not allowed.
    Raises ``ValueError`` on any violation.
    """
    sides = (("p1", my_side, my_action), ("p2", opp_side, opp_action))
    for player, side, _ in sides:
        if side.active_index < 0 and not side.has_any_conscious:
            raise ValueError(f"{player} has no Pokémon left: the battle is over")

    replacement_turn = any(side.active_index < 0 for _, side, _ in sides)
    for player, side, action in sides:
        if side.active_index < 0:
            if not action.is_switch:
                raise ValueError(
                    f"{player} must switch in a replacement, got {action}"
                )
            if not (0 <= action.index < len(side.pokemon)) \
                    or side.pokemon[action.index].is_fainted:
                raise ValueError(
                    f"{player} cannot replace with slot {action.index}: "
                    "it doesn't exist or has fainted"
                )
        elif replacement_turn:
            if not action.is_wait:
                raise ValueError(
                    f"{player} must WAIT while the opponent replaces, got {action}"
                )
        elif action.is_wait:
            raise ValueError(f"{player} can only WAIT during a replacement turn")


def _start_turn(
    my_side: FieldSide,
    opp_side: FieldSide,
    my_action: TrainerAction,
    opp_action: TrainerAction,
    turn: Optional[int],
    copy_sides: bool = True,
) -> tuple[FieldSide, FieldSide, Optional[TurnLog], list[tuple[tuple[str, int], ...]]]:
    """Everything before the move phase, shared by both resolvers.

    Validates the actions, copies the sides (unless ``copy_sides`` is False:
    then the turn is played on the given objects), applies switches (logged
    when ``turn`` is given) and returns the possible move orderings: one, or
    two on a speed tie. In a replacement turn there are no attacks, so the
    single ordering is empty.
    """
    _validate_actions(my_side, opp_side, my_action, opp_action)
    if copy_sides:
        my  = copy.deepcopy(my_side)
        opp = copy.deepcopy(opp_side)
    else:
        my, opp = my_side, opp_side
    log = TurnLog(turn, my_action, opp_action) if turn is not None else None

    # --- switches resolve first (deterministic) ---------------------------
    if my_action.is_switch:
        previous = my.active_index
        if _apply_switch(my, my_action.index) and log is not None:
            log.add_event(_switch_event("p1", my, previous))
    if opp_action.is_switch:
        previous = opp.active_index
        if _apply_switch(opp, opp_action.index) and log is not None:
            log.add_event(_switch_event("p2", opp, previous))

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
    return my, opp, log, orderings


def _log_skipped(
    log: TurnLog, player: Player, attacker: FieldSide, defender: FieldSide, idx: int,
) -> None:
    """Log that ``player``'s Pokémon fainted before it could move."""
    if attacker.active_index < 0 or defender.active_index < 0:
        return
    moves = attacker.active.moves
    move_name = (
        "Struggle" if idx == -1
        else moves[idx].name if 0 <= idx < len(moves)
        else f"<slot {idx}>"
    )
    log.add_event(_move_event(
        player, attacker, defender, idx, move_name, MoveResult.SKIPPED,
    ))


def _log_faints(
    log: TurnLog,
    player: Player,
    attacker: FieldSide,
    defender: FieldSide,
    defender_was_fainted: bool,
) -> None:
    """Log the faints a move just caused. Defender first: it is the one the
    move knocked out; the attacker can only faint from its own recoil."""
    if defender.active.is_fainted and not defender_was_fainted:
        log.add_event(FaintEvent(_other(player), defender.active.name))
    if attacker.active.is_fainted:
        log.add_event(FaintEvent(player, attacker.active.name))


def _is_replacement_turn(my_side: FieldSide, opp_side: FieldSide) -> bool:
    """A turn that starts with a fainted active Pokémon on either side."""
    return my_side.active_index < 0 or opp_side.active_index < 0


def _end_turn(my: FieldSide, opp: FieldSide, replacement_turn: bool) -> None:
    """End-of-turn bookkeeping, applied to every outcome.

    * A fainted active Pokémon leaves the field (``active_index = -1``).
    * Reflect / Light Screen count down by one on both sides, but not in a
      replacement turn: sending in a Pokémon after a faint takes no time.
      A screen set this turn (5) is therefore at 4 afterwards, so it
      protects for the turn it was used plus 4 more.
    """
    for side in (my, opp):
        if side.active_index >= 0 and side.active.is_fainted:
            side.active_index = -1
        if not replacement_turn:
            if side.reflect > 0:
                side.reflect -= 1
            if side.light_screen > 0:
                side.light_screen -= 1


def _resolve(
    my_side: FieldSide,
    opp_side: FieldSide,
    my_action: TrainerAction,
    opp_action: TrainerAction,
    turn: Optional[int],
) -> list[tuple[FieldSide, FieldSide, Fraction, Optional[TurnLog]]]:
    """Branching implementation behind ``resolve_turn`` and
    ``resolve_turn_with_log``. ``turn=None`` skips building logs (fast path
    for the agents' simulations); the log slot of each outcome is then None."""
    trace = turn is not None
    replacement_turn = _is_replacement_turn(my_side, opp_side)
    my, opp, start_log, orderings = _start_turn(
        my_side, opp_side, my_action, opp_action, turn,
    )
    ordering_prob = Fraction(1, len(orderings))

    # --- walk every (ordering × branch) path ------------------------------
    results: list[tuple[FieldSide, FieldSide, Fraction, Optional[TurnLog]]] = []

    def walk(
        ordering: tuple[tuple[str, int], ...],
        pos: int,
        my_state: FieldSide,
        opp_state: FieldSide,
        prob: Fraction,
        log: Optional[TurnLog],
    ) -> None:
        if prob == 0:
            return
        if pos >= len(ordering):
            _end_turn(my_state, opp_state, replacement_turn)
            if log is not None:
                log.probability = prob
            results.append((my_state, opp_state, prob, log))
            return

        who, idx = ordering[pos]
        player: Player = "p1" if who == "my" else "p2"
        attacker = my_state if who == "my" else opp_state
        defender = opp_state if who == "my" else my_state

        if attacker.active_index < 0 or attacker.active.is_fainted:
            if trace:
                log = log.copy()
                _log_skipped(log, player, attacker, defender, idx)
            walk(ordering, pos + 1, my_state, opp_state, prob, log)
            return

        for new_a, new_d, branch_prob, event in _apply_move_outcomes(
            attacker, defender, idx, player if trace else None,
        ):
            branch_log = log
            if trace:
                # Each branch continues its own copy of the log so far.
                branch_log = log.copy().add_event(event)
                _log_faints(branch_log, player, new_a, new_d, defender.active.is_fainted)
            if who == "my":
                walk(ordering, pos + 1, new_a, new_d, prob * branch_prob, branch_log)
            else:
                walk(ordering, pos + 1, new_d, new_a, prob * branch_prob, branch_log)

    for ordering in orderings:
        # Orderings start from the same switches but must not share a log.
        walk(ordering, 0, my, opp, ordering_prob,
             start_log.copy() if trace else None)

    return results
