from __future__ import annotations

from fractions import Fraction

from classes.pokemon import Pokemon
from classes.move import MoveCategory, Move
from enums.types import PokemonType

_LEVEL = 50

# ---------------------------------------------------------------------------
# 18×18 type chart — only non-neutral matchups are listed; everything else is 1×.
# Each value is an exact Fraction so 0.25 / 0.5 don't accumulate float error.
# ---------------------------------------------------------------------------
_TYPE_CHART: dict[PokemonType, dict[PokemonType, Fraction]] = {
    PokemonType.NORMAL: {
        PokemonType.ROCK:  Fraction(1, 2),
        PokemonType.GHOST: Fraction(0),
        PokemonType.STEEL: Fraction(1, 2),
    },
    PokemonType.FIRE: {
        PokemonType.FIRE:   Fraction(1, 2),
        PokemonType.WATER:  Fraction(1, 2),
        PokemonType.GRASS:  Fraction(2),
        PokemonType.ICE:    Fraction(2),
        PokemonType.BUG:    Fraction(2),
        PokemonType.ROCK:   Fraction(1, 2),
        PokemonType.DRAGON: Fraction(1, 2),
        PokemonType.STEEL:  Fraction(2),
    },
    PokemonType.WATER: {
        PokemonType.FIRE:   Fraction(2),
        PokemonType.WATER:  Fraction(1, 2),
        PokemonType.GRASS:  Fraction(1, 2),
        PokemonType.GROUND: Fraction(2),
        PokemonType.ROCK:   Fraction(2),
        PokemonType.DRAGON: Fraction(1, 2),
    },
    PokemonType.ELECTRIC: {
        PokemonType.WATER:  Fraction(2),
        PokemonType.ELECTRIC: Fraction(1, 2),
        PokemonType.GRASS:  Fraction(1, 2),
        PokemonType.GROUND: Fraction(0),
        PokemonType.FLYING: Fraction(2),
        PokemonType.DRAGON: Fraction(1, 2),
    },
    PokemonType.GRASS: {
        PokemonType.FIRE:   Fraction(1, 2),
        PokemonType.WATER:  Fraction(2),
        PokemonType.GRASS:  Fraction(1, 2),
        PokemonType.POISON: Fraction(1, 2),
        PokemonType.GROUND: Fraction(2),
        PokemonType.FLYING: Fraction(1, 2),
        PokemonType.BUG:    Fraction(1, 2),
        PokemonType.ROCK:   Fraction(2),
        PokemonType.DRAGON: Fraction(1, 2),
        PokemonType.STEEL:  Fraction(1, 2),
    },
    PokemonType.ICE: {
        PokemonType.FIRE:   Fraction(1, 2),
        PokemonType.WATER:  Fraction(1, 2),
        PokemonType.GRASS:  Fraction(2),
        PokemonType.ICE:    Fraction(1, 2),
        PokemonType.GROUND: Fraction(2),
        PokemonType.FLYING: Fraction(2),
        PokemonType.DRAGON: Fraction(2),
        PokemonType.STEEL:  Fraction(1, 2),
    },
    PokemonType.FIGHTING: {
        PokemonType.NORMAL: Fraction(2),
        PokemonType.ICE:    Fraction(2),
        PokemonType.POISON: Fraction(1, 2),
        PokemonType.FLYING: Fraction(1, 2),
        PokemonType.PSYCHIC: Fraction(1, 2),
        PokemonType.BUG:    Fraction(1, 2),
        PokemonType.ROCK:   Fraction(2),
        PokemonType.GHOST:  Fraction(0),
        PokemonType.DARK:   Fraction(2),
        PokemonType.STEEL:  Fraction(2),
        PokemonType.FAIRY:  Fraction(1, 2),
    },
    PokemonType.POISON: {
        PokemonType.GRASS:  Fraction(2),
        PokemonType.POISON: Fraction(1, 2),
        PokemonType.GROUND: Fraction(1, 2),
        PokemonType.ROCK:   Fraction(1, 2),
        PokemonType.GHOST:  Fraction(1, 2),
        PokemonType.STEEL:  Fraction(0),
        PokemonType.FAIRY:  Fraction(2),
    },
    PokemonType.GROUND: {
        PokemonType.FIRE:    Fraction(2),
        PokemonType.ELECTRIC: Fraction(2),
        PokemonType.GRASS:   Fraction(1, 2),
        PokemonType.POISON:  Fraction(2),
        PokemonType.FLYING:  Fraction(0),
        PokemonType.BUG:     Fraction(1, 2),
        PokemonType.ROCK:    Fraction(2),
        PokemonType.STEEL:   Fraction(2),
    },
    PokemonType.FLYING: {
        PokemonType.ELECTRIC: Fraction(1, 2),
        PokemonType.GRASS:    Fraction(2),
        PokemonType.FIGHTING: Fraction(2),
        PokemonType.BUG:      Fraction(2),
        PokemonType.ROCK:     Fraction(1, 2),
        PokemonType.STEEL:    Fraction(1, 2),
    },
    PokemonType.PSYCHIC: {
        PokemonType.FIGHTING: Fraction(2),
        PokemonType.POISON:   Fraction(2),
        PokemonType.PSYCHIC:  Fraction(1, 2),
        PokemonType.DARK:     Fraction(0),
        PokemonType.STEEL:    Fraction(1, 2),
    },
    PokemonType.BUG: {
        PokemonType.FIRE:     Fraction(1, 2),
        PokemonType.GRASS:    Fraction(2),
        PokemonType.FIGHTING: Fraction(1, 2),
        PokemonType.POISON:   Fraction(1, 2),
        PokemonType.FLYING:   Fraction(1, 2),
        PokemonType.PSYCHIC:  Fraction(2),
        PokemonType.GHOST:    Fraction(1, 2),
        PokemonType.DARK:     Fraction(2),
        PokemonType.STEEL:    Fraction(1, 2),
        PokemonType.FAIRY:    Fraction(1, 2),
    },
    PokemonType.ROCK: {
        PokemonType.FIRE:     Fraction(2),
        PokemonType.ICE:      Fraction(2),
        PokemonType.FIGHTING: Fraction(1, 2),
        PokemonType.GROUND:   Fraction(1, 2),
        PokemonType.FLYING:   Fraction(2),
        PokemonType.BUG:      Fraction(2),
        PokemonType.STEEL:    Fraction(1, 2),
    },
    PokemonType.GHOST: {
        PokemonType.NORMAL:  Fraction(0),
        PokemonType.PSYCHIC: Fraction(2),
        PokemonType.GHOST:   Fraction(2),
        PokemonType.DARK:    Fraction(1, 2),
    },
    PokemonType.DRAGON: {
        PokemonType.DRAGON: Fraction(2),
        PokemonType.STEEL:  Fraction(1, 2),
        PokemonType.FAIRY:  Fraction(0),
    },
    PokemonType.DARK: {
        PokemonType.FIGHTING: Fraction(1, 2),
        PokemonType.PSYCHIC:  Fraction(2),
        PokemonType.GHOST:    Fraction(2),
        PokemonType.DARK:     Fraction(1, 2),
        PokemonType.FAIRY:    Fraction(1, 2),
    },
    PokemonType.STEEL: {
        PokemonType.FIRE:    Fraction(1, 2),
        PokemonType.WATER:   Fraction(1, 2),
        PokemonType.ELECTRIC: Fraction(1, 2),
        PokemonType.ICE:     Fraction(2),
        PokemonType.ROCK:    Fraction(2),
        PokemonType.STEEL:   Fraction(1, 2),
        PokemonType.FAIRY:   Fraction(2),
    },
    PokemonType.FAIRY: {
        PokemonType.FIRE:     Fraction(1, 2),
        PokemonType.FIGHTING: Fraction(2),
        PokemonType.POISON:   Fraction(1, 2),
        PokemonType.DRAGON:   Fraction(2),
        PokemonType.DARK:     Fraction(2),
        PokemonType.STEEL:    Fraction(1, 2),
    },
}


def hit_chance(
    move: Move,
    attacker_accuracy_stage: int = 0,
    defender_evasion_stage: int = 0,
) -> Fraction:
    """Probability the move hits, as an exact Fraction in [0, 1].

    Uses the Gen III+ accuracy formula:

        final = move.accuracy/100 * acc_stage_mult / eva_stage_mult

    where the stage multiplier is ``(3+N)/3`` for N ≥ 0 and ``3/(3-N)``
    for N < 0 — the same table used for accuracy/evasion in
    ``StatStages.multiplier``.

    Parameters
    ----------
    move                    : The Move being used.
    attacker_accuracy_stage : Attacker's accuracy stage, -6..+6.
    defender_evasion_stage  : Defender's evasion stage, -6..+6.

    Returns
    -------
    ``Fraction(1)`` if ``move.accuracy is None`` (never-miss moves), else
    the clamped probability. Clamping at 1 handles the case where a +6
    accuracy stage on a 100%-accuracy move would otherwise exceed 1.
    """
    if move.accuracy is None:
        return Fraction(1)

    if not -6 <= attacker_accuracy_stage <= 6:
        raise ValueError(f"accuracy stage out of range: {attacker_accuracy_stage}")
    if not -6 <= defender_evasion_stage <= 6:
        raise ValueError(f"evasion stage out of range: {defender_evasion_stage}")

    def stage_mult(s: int) -> Fraction:
        return Fraction(3 + s, 3) if s >= 0 else Fraction(3, 3 - s)

    chance = (
        Fraction(move.accuracy, 100)
        * stage_mult(attacker_accuracy_stage)
        / stage_mult(defender_evasion_stage)
    )
    return max(Fraction(0), min(Fraction(1), chance))

# Accuracy / evasion stage multipliers as floats: (3+N)/3 for N >= 0,
# 3/(3-N) for N < 0. Index with ``stage + 6``.
_ACC_STAGE_FLOAT = tuple(
    (3 + s) / 3 if s >= 0 else 3 / (3 - s) for s in range(-6, 7)
)


def hit_chance_float(
    move: Move,
    attacker_accuracy_stage: int = 0,
    defender_evasion_stage: int = 0,
) -> float:
    """Same as :func:`hit_chance`, as a float, for rolling dice fast.

    Skips the exact ``Fraction`` arithmetic (and the stage range checks),
    which costs far more than the roll itself. Use it when only the roll
    matters, not an exact probability.
    """
    if move.accuracy is None:
        return 1.0
    chance = (
        move.accuracy / 100
        * _ACC_STAGE_FLOAT[attacker_accuracy_stage + 6]
        / _ACC_STAGE_FLOAT[defender_evasion_stage + 6]
    )
    return 1.0 if chance > 1.0 else chance


def _type_effectiveness(
    move_type: PokemonType,
    defender_types: tuple[PokemonType, ...],
) -> Fraction:
    """Combined Gen VI+ type effectiveness, exact as a Fraction."""
    effectiveness = Fraction(1, 1)
    row = _TYPE_CHART.get(move_type, {})
    for defender_type in defender_types:
        effectiveness *= row.get(defender_type, Fraction(1, 1))
    return effectiveness


def calculate_damage(
    attacker: Pokemon,
    defender: Pokemon,
    move_index: int,
    *,
    reflect: int = 0,
    light_screen: int = 0,
    attack_multiplier: Fraction = Fraction(1, 1),
    defense_multiplier: Fraction = Fraction(1, 1),
) -> int:
    """Damage dealt by a single-target, non-critical hit **at max roll**.

    Parameters
    ----------
    attacker             : The attacking Pokémon.
    defender             : The defending Pokémon.
    move_index           : Index into ``attacker.moves``.
    reflect              : Turns of Reflect on the defender's side (> 0 = active).
    light_screen         : Turns of Light Screen on the defender's side.
    attack_multiplier    : Stat-stage multiplier for the attacker's offensive
                           stat (Attack / Sp. Atk).
    defense_multiplier   : Stat-stage multiplier for the defender's defensive
                           stat (Defense / Sp. Def).

    Returns
    -------
    Damage as an ``int``. ``0`` for status moves or type immunities;
    ``>= 1`` for any damaging hit that connects.
    """
    move = attacker.moves[move_index]

    if move.category is MoveCategory.STATUS or move.power is None:
        return 0

    # --- offensive / defensive stats, with stages applied ------------------
    if move.category is MoveCategory.PHYSICAL:
        raw_attack  = attacker.stats.attack
        raw_defense = defender.stats.defense
    else:
        raw_attack  = attacker.stats.sp_attack
        raw_defense = defender.stats.sp_defense

    attack_stat  = max(1, int(raw_attack  * attack_multiplier))
    defense_stat = max(1, int(raw_defense * defense_multiplier))

    # --- base damage (max roll = 100, so no random-roll multiplication) ----
    damage = ((2 * _LEVEL // 5 + 2) * move.power * attack_stat) // defense_stat
    damage = damage // 50 + 2

    # --- type effectiveness -------------------------------------------------
    effectiveness = _type_effectiveness(move.type, defender.types)
    if effectiveness == 0:
        return 0

    # --- STAB ---------------------------------------------------------------
    if move.type in attacker.types:
        damage = damage * 3 // 2

    # --- type chart ---------------------------------------------------------
    damage = damage * effectiveness.numerator // effectiveness.denominator

    # --- screens ------------------------------------------------------------
    screen_turns = (
        reflect if move.category is MoveCategory.PHYSICAL else light_screen
    )
    if screen_turns > 0:
        damage //= 2

    # Damaging moves always deal at least 1 HP unless immune.
    return max(1, damage)