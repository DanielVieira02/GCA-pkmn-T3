from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import random
from typing import Optional

from agents_implementations.montecarlo_agent import MonteCarloAgent
from battle_system.turn_resolver import resolve_turn_sampled, resolve_turn_with_log
from classes.field_side import FieldSide
from classes.info_classes import BattleStatistics, PokemonAvgStatistics
from classes.pokemon import Pokemon
from classes.turn_log import TurnLog
from utils import create_random_pokemon

type PokemonTeam = tuple[Pokemon, Pokemon, Pokemon]

class PkmnGCA:
    _battles_per_simulation: int = 1

    def __init__(self, battles_per_simulation: int = 1) -> None:
        self._battles_per_simulation = battles_per_simulation

    def generate_random_team(self) -> PokemonTeam:
        return (
            create_random_pokemon(),
            create_random_pokemon(),
            create_random_pokemon()
        )

    def calculate_fitness(self, team_a: PokemonTeam, team_b: PokemonTeam) -> tuple[PokemonAvgStatistics, PokemonAvgStatistics]:
        battles: list[BattleStatistics] = []
        
        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(
                    self._simulate_battle, team_a, team_b,
                    agent_max_turns=2, battle_max_turns=100, seed=42,
                    simulation_id=i+1
                )
                for i in range(self._battles_per_simulation)
            ]
            for future in as_completed(futures):
                statistics = future.result()
                battles.append(statistics)

        return (
            PokemonAvgStatistics(battles=battles, player="p1"),
            PokemonAvgStatistics(battles=battles, player="p2"),
        )

    def _simulate_battle(self, 
        team_a: PokemonTeam, 
        team_b: PokemonTeam,
        agent_max_turns: int = 2,
        battle_max_turns: int = 100,
        seed: Optional[int] = None,
        simulation_id: int = os.getpid()
    ) -> BattleStatistics:
        
        def _winner(
            player_a_side: FieldSide,
            player_b_side: FieldSide,
            player_a_name: str,
            player_b_name: str,
        ) -> Optional[str]:
            """The winner's name, ``"Tie"``, or ``None`` while both sides can fight.

            Replacing a fainted Pokémon is not handled here: it is a turn of its
            own, resolved by the turn resolver (see ``resolve_turn``).
            """
            a_alive = player_a_side.has_any_conscious
            b_alive = player_b_side.has_any_conscious
            if a_alive and b_alive:
                return None
            if not a_alive and not b_alive:
                return "Tie"
            return player_a_name if a_alive else player_b_name        
        
        player_1 = MonteCarloAgent(
            FieldSide(pokemon=list(team_a), active_index=0),
            max_turns=agent_max_turns,
        )
        player_2 = MonteCarloAgent(
            FieldSide(pokemon=list(team_b), active_index=0),
            max_turns=agent_max_turns,
        )

        player_1_side = player_1.field_side
        player_2_side = player_2.field_side

        battle_log = BattleStatistics(player_a=player_1_side, player_b=player_2_side)

        print(f"\t\tStarting simulation {simulation_id} of {self._battles_per_simulation}...")

        for turn in range(0, battle_max_turns):
            player_1_action = player_1.choose_action(player_2_side)
            player_2_action = player_2.choose_action(player_1_side)

            turn_solved = resolve_turn_sampled(player_1_side, player_2_side, player_1_action, player_2_action, turn=turn)
            if not turn_solved:
                break

            player_1_side, player_2_side, _, turn_log = turn_solved

            if turn_log:
                battle_log.apply_turn(turn_log)

            player_1.field_side = player_1_side
            player_2.field_side = player_2_side

            winner = _winner(
                player_1_side, player_2_side, "p1", "p2"
            )

            if winner is not None:
                battle_log.finish(winner)
                break

        print(f"\t\tFinished simulation {simulation_id} of {self._battles_per_simulation}")

        return battle_log
