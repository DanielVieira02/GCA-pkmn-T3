"""Battle driver: two PlayerAgents, resolve_turn, and Showdown-format logging.

Usage from the command line or another module:

    winner, turns = run_battle(alice_agent, bob_agent)

The logger is diff-based: it snapshots the state *with switches applied*
before calling ``resolve_turn``, samples one outcome by weight, and emits
Showdown-format lines by comparing pre and post. PP is used as the reliable
signal for "did this Pokémon actually get to move?".
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Optional

from agents_implementations.montecarlo_agent import MonteCarloAgent
from battle_system.damage_calc import _type_effectiveness   # internal helper; used only for |-immune|
from classes.field_side import FieldSide
from classes.move import Move, MoveCategory, StatChange
from classes.player_agent import PlayerAgent
from classes.pokemon import Pokemon, StatBlock
from battle_system.turn_resolver import resolve_turn
from classes.trainer_action import TrainerAction
from enums.types import PokemonType


_MOVE_STAT_NAMES = {
    "atk": "attack",
    "def": "defense",
    "spa": "sp_attack",
    "spd": "sp_defense",
    "spe": "speed",
    "accuracy": "accuracy",
    "evasion": "evasion",
}


def _move_stat_changes(move_data: dict) -> tuple[StatChange, ...]:
    changes = []

    def add_boosts(boosts: dict, target: str, chance: int = 100) -> None:
        for stat, stages in boosts.items():
            stat_name = _MOVE_STAT_NAMES.get(stat)
            if stat_name is not None:
                changes.append(StatChange(stat_name, stages, target, chance))

    target = "user" if move_data.get("target") == "self" else "target"
    add_boosts(move_data.get("boosts", {}), target)
    add_boosts(move_data.get("self", {}).get("boosts", {}), "user")

    secondary = move_data.get("secondary", {})
    chance = secondary.get("chance", 100)
    add_boosts(secondary.get("boosts", {}), "target", chance)
    add_boosts(secondary.get("self", {}).get("boosts", {}), "user", chance)
    return tuple(changes)


def _move_from_data(move_data: dict) -> Optional[Move]:
    category = MoveCategory(move_data["category"])
    power = move_data["basePower"]
    if category is MoveCategory.STATUS:
        power = None
    elif not 1 <= power <= 250:
        # The battle engine models fixed base power, not variable-power moves.
        return None

    accuracy = move_data["accuracy"]
    if accuracy is True:
        accuracy = None

    return Move(
        name=move_data["name"],
        type=PokemonType(move_data["type"]),
        category=category,
        power=power,
        accuracy=accuracy,
        pp=move_data["pp"],
        priority=move_data["priority"],
        stat_changes=_move_stat_changes(move_data),
    )


def _normalize_move_name(name: str) -> str:
    return "".join(character for character in name.casefold() if character.isalnum())


def create_pokemon(
    pokedex_number: int,
    move_names: Optional[list[str]] = None,
) -> Pokemon:
    """Create a Pokémon with random learnset moves or the specified move names."""
    if isinstance(pokedex_number, bool) or not isinstance(pokedex_number, int):
        raise TypeError("pokedex_number must be an integer")
    if move_names is not None:
        if not isinstance(move_names, list) or any(
            not isinstance(name, str) for name in move_names
        ):
            raise TypeError("move_names must be a list of strings")
        if len(move_names) > 4:
            raise ValueError("A Pokémon can have at most 4 moves")

    data_dir = Path(__file__).resolve().parent
    with (data_dir / "pokedex.json").open(encoding="utf-8") as pokedex_file:
        pokedex_data = json.load(pokedex_file)
    with (data_dir / "learnsets.json").open(encoding="utf-8") as learnsets_file:
        learnsets_data = json.load(learnsets_file)
    with (data_dir / "moves.json").open(encoding="utf-8") as moves_file:
        moves_data = json.load(moves_file)

    learnsets_by_name = {
        entry["name"]: entry for entry in learnsets_data["pokemon"]
    }
    species_for_number = [
        (species_id, species)
        for species_id, species in pokedex_data.items()
        if species["num"] == pokedex_number
    ]
    if not species_for_number:
        raise ValueError(f"No Pokémon has Pokédex number {pokedex_number}")

    species = next(
        (
            (species_data, learnsets_by_name[species_id])
            for species_id, species_data in species_for_number
            if species_id in learnsets_by_name
        ),
        None,
    )
    if species is None:
        names = ", ".join(data["name"] for _, data in species_for_number)
        raise ValueError(
            f"No learnset is available for Pokédex number {pokedex_number} "
            f"({names})"
        )

    species_data, species_learnset = species
    compatible_move_ids = []
    for move_index in species_learnset["learnset"]:
        compatible_move_ids.append(learnsets_data["moves"][move_index])

    pokemon_moves: list[Move]
    if move_names is None:
        compatible_moves: list[Move] = []
        for move_id in compatible_move_ids:
            move = _move_from_data(moves_data[move_id])
            if move is not None:
                compatible_moves.append(move)
        pokemon_moves = random.sample(
            compatible_moves, k=min(4, len(compatible_moves))
        )
    else:
        move_ids_by_name = {
            _normalize_move_name(name): move_id
            for move_id, data in moves_data.items()
            for name in (move_id, data["name"])
        }
        pokemon_moves = []
        selected_move_ids = set()
        for move_name in move_names:
            move_id = move_ids_by_name.get(_normalize_move_name(move_name))
            if move_id is None:
                raise ValueError(f"Unknown move name: {move_name!r}")
            if move_id not in compatible_move_ids:
                raise ValueError(
                    f"{move_name!r} is not in {species_data['name']}'s learnset"
                )
            if move_id in selected_move_ids:
                raise ValueError(f"Duplicate move: {move_name!r}")

            move = _move_from_data(moves_data[move_id])
            if move is None:
                raise ValueError(
                    f"{move_name!r} cannot be represented by the battle engine"
                )
            selected_move_ids.add(move_id)
            pokemon_moves.append(move)

    base_stats = species_data["baseStats"]
    return Pokemon(
        name=species_data["name"],
        pokedex_number=species_data["num"],
        types=tuple(PokemonType(pokemon_type) for pokemon_type in species_data["types"]),
        base_stats=StatBlock(
            hp=base_stats["hp"],
            attack=base_stats["atk"],
            defense=base_stats["def"],
            sp_attack=base_stats["spa"],
            sp_defense=base_stats["spd"],
            speed=base_stats["spe"],
        ),
        moves=pokemon_moves,
    )


# ---------------------------------------------------------------------------
# Showdown-format primitives
# ---------------------------------------------------------------------------

def _hp_str(pokemon) -> str:
    return f"{pokemon.current_hp}/{pokemon.max_hp}"


def _details(pokemon) -> str:
    return f"{pokemon.name}, L50"


def _move_priority(side: FieldSide, index: Optional[int]) -> int:
    if index is None or index == -1 or side.active_index < 0:
        return 0
    if not 0 <= index < len(side.active.moves):
        return 0
    return side.active.moves[index].priority


def _slot(tag: str) -> str:
    """'p1' → 'p1a', 'p2' → 'p2a'."""
    return f"{tag}a"


# ---------------------------------------------------------------------------
# Turn logging
# ---------------------------------------------------------------------------

def _log_one_move(evt: dict) -> list[str]:
    """Return the Showdown lines for one resolved move event."""
    atk_pre  = evt["attacker_pre"]
    atk_post = evt["attacker_post"]
    dfn_pre  = evt["defender_pre"]
    dfn_post = evt["defender_post"]
    idx      = evt["index"]
    atk_tag  = _slot(evt["attacker_tag"])
    dfn_tag  = "p2a" if atk_tag == "p1a" else "p1a"

    atk_idx = atk_pre.active_index
    dfn_idx = dfn_pre.active_index
    if atk_idx < 0 or dfn_idx < 0:
        return []

    atk_before = atk_pre.pokemon[atk_idx]
    atk_after  = atk_post.pokemon[atk_idx]
    dfn_before = dfn_pre.pokemon[dfn_idx]
    dfn_after  = dfn_post.pokemon[dfn_idx]

    # PP decrease is the reliable signal that the move actually happened.
    if idx != -1 and 0 <= idx < len(atk_before.moves):
        if atk_after.moves[idx].pp >= atk_before.moves[idx].pp:
            return []  # attacker fainted before their turn

    atk_name = atk_before.name
    dfn_name = dfn_before.name
    lines: list[str] = []

    # ---- Struggle -------------------------------------------------------
    if idx == -1:
        lines.append(f"|move|{atk_tag}: {atk_name}|Struggle|{dfn_tag}: {dfn_name}")
        dfn_dmg = dfn_before.current_hp - dfn_after.current_hp
        atk_dmg = atk_before.current_hp - atk_after.current_hp
        if dfn_dmg > 0:
            lines.append(f"|-damage|{dfn_tag}: {dfn_name}|{_hp_str(dfn_after)}")
        if atk_dmg > 0:
            lines.append(
                f"|-damage|{atk_tag}: {atk_name}|{_hp_str(atk_after)}|[from] Recoil"
            )
        if dfn_after.is_fainted:
            lines.append(f"|faint|{dfn_tag}: {dfn_name}")
        return lines

    move = atk_before.moves[idx]
    lines.append(f"|move|{atk_tag}: {atk_name}|{move.name}|{dfn_tag}: {dfn_name}")

    dfn_dmg = dfn_before.current_hp - dfn_after.current_hp

    # ---- miss / immune --------------------------------------------------
    if move.category is not MoveCategory.STATUS and dfn_dmg == 0:
        if _type_effectiveness(move.type, dfn_before.types) == 0:
            lines.append(f"|-immune|{dfn_tag}: {dfn_name}")
        else:
            lines.append(f"|-miss|{atk_tag}: {atk_name}|{dfn_tag}: {dfn_name}")
        return lines

    # Status move that changed nothing (miss, or already maxed).
    if move.category is MoveCategory.STATUS:
        any_change = any(
            (
                atk_pre.stat_stages[c.stat] if c.target == "user"
                else dfn_pre.stat_stages[c.stat]
            ) != (
                atk_post.stat_stages[c.stat] if c.target == "user"
                else dfn_post.stat_stages[c.stat]
            )
            for c in move.stat_changes
        )
        if not any_change and move.accuracy is not None:
            lines.append(f"|-miss|{atk_tag}: {atk_name}|{dfn_tag}: {dfn_name}")
            return lines

    # ---- damage ---------------------------------------------------------
    if dfn_dmg > 0:
        lines.append(f"|-damage|{dfn_tag}: {dfn_name}|{_hp_str(dfn_after)}")

    # ---- stat changes ---------------------------------------------------
    for c in move.stat_changes:
        if c.target == "user":
            before = atk_pre.stat_stages[c.stat]
            after  = atk_post.stat_stages[c.stat]
            target_tag, target_name = atk_tag, atk_name
        else:
            before = dfn_pre.stat_stages[c.stat]
            after  = dfn_post.stat_stages[c.stat]
            target_tag, target_name = dfn_tag, dfn_name
        delta = after - before
        if delta > 0:
            lines.append(f"|-boost|{target_tag}: {target_name}|{c.stat}|{delta}")
        elif delta < 0:
            lines.append(f"|-unboost|{target_tag}: {target_name}|{c.stat}|{-delta}")

    # ---- faint ----------------------------------------------------------
    if dfn_after.is_fainted:
        lines.append(f"|faint|{dfn_tag}: {dfn_name}")

    return lines


def _log_turn(
    turn_num: int,
    my_pre: FieldSide,
    opp_pre: FieldSide,
    my_post: FieldSide,
    opp_post: FieldSide,
    my_switched: bool,
    opp_switched: bool,
    my_action: TrainerAction,
    opp_action: TrainerAction,
) -> list[str]:
    """Return the Showdown lines for one resolved turn.

    ``my_pre`` / ``opp_pre`` must be snapshots *with switches applied* —
    i.e. the state the resolver's move phase starts from.
    """
    lines = [f"|turn|{turn_num}"]

    if my_switched:
        mon = my_pre.pokemon[my_pre.active_index]
        lines.append(f"|switch|p1a: {mon.name}|{_details(mon)}|{_hp_str(mon)}")
    if opp_switched:
        mon = opp_pre.pokemon[opp_pre.active_index]
        lines.append(f"|switch|p2a: {mon.name}|{_details(mon)}|{_hp_str(mon)}")

    events: list[dict] = []
    if my_action.is_attack:
        events.append({
            "attacker_tag": "p1",
            "index": my_action.index,
            "attacker_pre": my_pre, "attacker_post": my_post,
            "defender_pre": opp_pre, "defender_post": opp_post,
            "priority": _move_priority(my_pre, my_action.index),
            "speed": my_pre.pokemon[my_pre.active_index].stats.speed,
        })
    if opp_action.is_attack:
        events.append({
            "attacker_tag": "p2",
            "index": opp_action.index,
            "attacker_pre": opp_pre, "attacker_post": opp_post,
            "defender_pre": my_pre, "defender_post": my_post,
            "priority": _move_priority(opp_pre, opp_action.index),
            "speed": opp_pre.pokemon[opp_pre.active_index].stats.speed,
        })
    events.sort(key=lambda e: (e["priority"], e["speed"]), reverse=True)

    for evt in events:
        lines.extend(_log_one_move(evt))

    return lines


# ---------------------------------------------------------------------------
# Post-turn replacement / winner detection
# ---------------------------------------------------------------------------

def _handle_faints_and_replace(
    my_side: FieldSide,
    opp_side: FieldSide,
    alice_name: str,
    bob_name: str,
    out,
) -> Optional[str]:
    """If a side's active fainted, replace it — or declare a winner.
    Returns the winner's name, or ``None`` if the battle continues."""
    my_dead  = all(p.is_fainted for p in my_side.pokemon)
    opp_dead = all(p.is_fainted for p in opp_side.pokemon)
    if my_dead and opp_dead:
        out("|tie")
        return "Tie"

    if my_side.active_index == -1:
        replacement = next(
            (i for i, p in enumerate(my_side.pokemon) if not p.is_fainted), None
        )
        if replacement is None:
            out(f"|win|{bob_name}")
            return bob_name
        my_side.active_index = replacement
        my_side.stat_stages.reset()
        mon = my_side.pokemon[replacement]
        out(f"|switch|p1a: {mon.name}|{_details(mon)}|{_hp_str(mon)}")

    if opp_side.active_index == -1:
        replacement = next(
            (i for i, p in enumerate(opp_side.pokemon) if not p.is_fainted), None
        )
        if replacement is None:
            out(f"|win|{alice_name}")
            return alice_name
        opp_side.active_index = replacement
        opp_side.stat_stages.reset()
        mon = opp_side.pokemon[replacement]
        out(f"|switch|p2a: {mon.name}|{_details(mon)}|{_hp_str(mon)}")

    return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_battle(
    alice: PlayerAgent,
    bob: PlayerAgent,
    alice_name: str = "Alice",
    bob_name: str = "Bob",
    max_turns: int = 200,
    seed: Optional[int] = None,
    log: bool = True,
) -> tuple[str, int]:
    """Run a full battle between two agents.

    Returns
    -------
    ``(winner_name, turn_count)``. ``winner_name`` is ``"Alice"``,
    ``"Bob"``, or ``"Tie"`` (either a real tie or ``max_turns`` reached).
    """
    rng = random.Random(seed)

    my_side  = alice.field_side
    opp_side = bob.field_side

    def out(line: str) -> None:
        if log:
            print(line)

    # ---- header ---------------------------------------------------------
    out(f"|player|p1|{alice_name}")
    out(f"|player|p2|{bob_name}")
    out("|start")
    a0 = my_side.pokemon[my_side.active_index]
    b0 = opp_side.pokemon[opp_side.active_index]
    out(f"|switch|p1a: {a0.name}|{_details(a0)}|{_hp_str(a0)}")
    out(f"|switch|p2a: {b0.name}|{_details(b0)}|{_hp_str(b0)}")

    for turn in range(1, max_turns + 1):
        # ---- actions ---------------------------------------------------
        a_action = alice.choose_action(opponent=opp_side)
        b_action = bob.choose_action(opponent=my_side)

        # ---- pre-turn snapshots with switches applied ------------------
        my_pre  = copy.deepcopy(my_side)
        opp_pre = copy.deepcopy(opp_side)
        orig_my_active  = my_pre.active_index
        orig_opp_active = opp_pre.active_index

        if a_action.is_switch and 0 <= a_action.index < len(my_pre.pokemon):
            target = my_pre.pokemon[a_action.index]
            if not target.is_fainted and a_action.index != my_pre.active_index:
                my_pre.active_index = a_action.index
                my_pre.stat_stages.reset()

        if b_action.is_switch and 0 <= b_action.index < len(opp_pre.pokemon):
            target = opp_pre.pokemon[b_action.index]
            if not target.is_fainted and b_action.index != opp_pre.active_index:
                opp_pre.active_index = b_action.index
                opp_pre.stat_stages.reset()

        my_switched  = my_pre.active_index  != orig_my_active
        opp_switched = opp_pre.active_index != orig_opp_active

        # ---- resolve + sample ------------------------------------------
        outcomes = resolve_turn(my_side, opp_side, a_action, b_action)
        if not outcomes:
            out("|tie")
            return "Tie", turn

        my_side, opp_side, _ = rng.choices(
            outcomes,
            weights=[p for _, _, p in outcomes],
            k=1,
        )[0]

        # ---- log -------------------------------------------------------
        for line in _log_turn(
            turn, my_pre, opp_pre, my_side, opp_side,
            my_switched, opp_switched, a_action, b_action,
        ):
            out(line)

        # ---- sync agent references -------------------------------------
        alice.field_side = my_side
        bob.field_side   = opp_side

        # ---- post-turn faints / winner ---------------------------------
        winner = _handle_faints_and_replace(
            my_side, opp_side, alice_name, bob_name, out,
        )
        if winner is not None:
            return winner, turn

    out("|tie")
    return "Tie", max_turns


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import random as _random

    class RandomAgent(PlayerAgent):
        """Uniform-random legal actions — deterministic with a seed."""

        def __init__(self, field_side, seed=None):
            super().__init__(field_side)
            self._rng = _random.Random(seed)

        def choose_action(self, opponent):
            return self._rng.choice(self.available_actions())


    def _mon(name, dex, types, hp, atk, dfn, spa, spd, spe, moves):
        return Pokemon(
            name=name, pokedex_number=dex, types=types,
            base_stats=StatBlock(hp=hp, attack=atk, defense=dfn,
                                 sp_attack=spa, sp_defense=spd, speed=spe),
            moves=moves,
        )

    # A couple of simple moves for the demo.
    thunderbolt = Move("Thunderbolt", PokemonType.ELECTRIC, MoveCategory.SPECIAL,
                       power=90, accuracy=100, pp=15)
    flamethrower = Move("Flamethrower", PokemonType.FIRE, MoveCategory.SPECIAL,
                        power=90, accuracy=100, pp=15)
    body_slam    = Move("Body Slam", PokemonType.NORMAL, MoveCategory.PHYSICAL,
                        power=85, accuracy=100, pp=15)
    swords_dance = Move("Swords Dance", PokemonType.NORMAL, MoveCategory.STATUS,
                        accuracy=None, pp=20,
                        stat_changes=(StatChange("attack", +2, "user"),))
    crunch       = Move("Crunch", PokemonType.DARK, MoveCategory.PHYSICAL,
                        power=80, accuracy=100, pp=15,
                        stat_changes=(StatChange("sp_defense", -1, "target", chance=20),))

    alice_team = [
        create_pokemon(3, ["Leaf Storm", "Sludge Bomb", "Earth Power", "Energy Ball"]),
        create_pokemon(145, ["Thunderbolt", "Hurricane", "Ancient Power", "Thunder"])
    ]
    bob_team = [
        create_pokemon(9, ["Hydro Pump", "Ice Beam", "Withdraw", "Rapid Spin"]),
        create_pokemon(6, ["Fire Punch", "Acrobatics", "Dragon Dance", "Earthquake"]),
        create_pokemon(113, ["Calm Mind", "Hyper Voice"])
    ]

    battles = 1

    print(alice_team)
    print(bob_team)

    winners = {
        "Alice": 0,
        "Bob": 0
    }

    while battles > 0:
        alice = MonteCarloAgent(FieldSide(pokemon=alice_team, active_index=0), max_turns=2)
        bob   = MonteCarloAgent(FieldSide(pokemon=bob_team,   active_index=0), max_turns=2)
        winner, turns = run_battle(alice, bob, max_turns=100, seed=42)
        print(f"\n--- {winner} wins in {turns} turns ---")
        winners[winner] += 1
        battles = battles - 1

    print(winners)
