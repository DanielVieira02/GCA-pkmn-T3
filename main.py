"""Battle driver: two PlayerAgents, resolve_turn, and turn logging.

Usage from the command line or another module:

    winner, turns = run_battle(alice_agent, bob_agent)

Each turn, ``resolve_turn_with_log`` enumerates every outcome together with
the ``TurnLog`` that describes it (see ``classes/turn_log.py``); one outcome
is sampled by weight and its log printed. Pass ``history=[]`` to
``run_battle`` to collect the logs.
"""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed

import copy
import random
from typing import Optional

from agents_implementations.montecarlo_agent import MonteCarloAgent
from classes.field_side import FieldSide
from classes.info_classes import PokemonAvgStatistics
from classes.move import Move, MoveCategory, StatChange
from classes.player_agent import PlayerAgent
from classes.pokemon import Pokemon, StatBlock
from battle_system.turn_resolver import resolve_turn_with_log
from classes.turn_log import TurnLog
from enums.types import PokemonType
from gca.gca import GeneticCompetitiveAlgorithm
from gca.pkmn_gca_implementation import PkmnGCA, PokemonTeam
from utils import create_pokemon


# ---------------------------------------------------------------------------
# Winner detection
# ---------------------------------------------------------------------------

def _winner(
    my_side: FieldSide,
    opp_side: FieldSide,
    alice_name: str,
    bob_name: str,
) -> Optional[str]:
    """The winner's name, ``"Tie"``, or ``None`` while both sides can fight.

    Replacing a fainted Pokémon is not handled here: it is a turn of its
    own, resolved by the turn resolver (see ``resolve_turn``).
    """
    my_alive = my_side.has_any_conscious
    opp_alive = opp_side.has_any_conscious
    if my_alive and opp_alive:
        return None
    if not my_alive and not opp_alive:
        return "Tie"
    return alice_name if my_alive else bob_name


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
    history: Optional[list[TurnLog]] = None,
) -> tuple[str, int]:
    """Run a full battle between two agents.

    Pass a list as ``history`` to collect one :class:`TurnLog` per turn.
    After a faint, the next turn is a replacement turn: both agents are
    asked again, the fainted side picks who comes in and the other WAITs
    (see ``FieldSide.available_actions``). It counts towards ``max_turns``.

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
    out(f"{alice_name} (p1) vs {bob_name} (p2)")
    out(f"p1 sent out {my_side.active.name}")
    out(f"p2 sent out {opp_side.active.name}")

    for turn in range(1, max_turns + 1):
        # ---- actions ---------------------------------------------------
        a_action = alice.choose_action(opponent=opp_side)
        b_action = bob.choose_action(opponent=my_side)

        # ---- resolve + sample ------------------------------------------
        outcomes = resolve_turn_with_log(
            my_side, opp_side, a_action, b_action, turn=turn,
        )
        if not outcomes:
            out("Tie")
            return "Tie", turn

        my_side, opp_side, _, turn_log = rng.choices(
            outcomes,
            weights=[p for _, _, p, _ in outcomes],
            k=1,
        )[0]

        # ---- sync agent references -------------------------------------
        alice.field_side = my_side
        bob.field_side   = opp_side

        winner = _winner(my_side, opp_side, alice_name, bob_name)

        # ---- log -------------------------------------------------------
        if history is not None:
            history.append(turn_log)
        out(str(turn_log))

        if winner is not None:
            out("Tie" if winner == "Tie" else f"{winner} wins")
            return winner, turn

    out(f"Tie (turn limit of {max_turns} reached)")
    return "Tie", max_turns


def play_monte_carlo_battle(
    alice_team: list[Pokemon],
    bob_team: list[Pokemon],
    agent_max_turns: int = 2,
    battle_max_turns: int = 100,
    seed: Optional[int] = None,
) -> tuple[str, int]:
    """Run one silent MonteCarloAgent vs MonteCarloAgent battle.

    Lives at module level so it can be pickled and run in a worker process.
    The teams are deep-copied so the caller's Pokémon are never mutated.
    """
    alice = MonteCarloAgent(
        FieldSide(pokemon=copy.deepcopy(alice_team), active_index=0),
        max_turns=agent_max_turns,
    )
    bob = MonteCarloAgent(
        FieldSide(pokemon=copy.deepcopy(bob_team), active_index=0),
        max_turns=agent_max_turns,
    )
    return run_battle(alice, bob, max_turns=battle_max_turns, seed=seed, log=False)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    battles_per_individual = 8
    population_size = 1
    
    pkmn_gca = PkmnGCA(battles_per_simulation=battles_per_individual)
    gca_runner = GeneticCompetitiveAlgorithm[PokemonTeam, tuple[PokemonAvgStatistics, PokemonAvgStatistics]](
        generate_random_sample=pkmn_gca.generate_random_team,
        calculate_fitness=pkmn_gca.calculate_fitness,
        log=True
    )

    gca_runner.initial_random_population(population_size)
    result = gca_runner.run_fitness()

    for r in result.values():
        print("=" * 180)
        r[0].log()
        print("=" * 180)
        r[1].log()
