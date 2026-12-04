from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from agents_implementations.montecarlo_agent import MonteCarloAgent
from battle_record import BattleRecord, new_battle_id
from battle_system.turn_resolver import resolve_turn_sampled, resolve_turn_with_log
from classes.field_side import FieldSide
from classes.info_classes import BattleStatistics, PokemonAvgStatistics
from classes.move import Move, MoveCategory
from classes.pokemon import Pokemon
from classes.turn_log import TurnLog
from utils import SpeciesData, get_database

type PokemonTeam = tuple[Pokemon, Pokemon, Pokemon]


@lru_cache(maxsize=None)
def _species_by_name() -> dict[str, SpeciesData]:
    """Species data keyed by display name (``Pokemon.name``), built once."""
    return {s.name: s for s in get_database().species.values()}

@dataclass(slots=True)
class _MoveRecord:
    """How a move did for one species, over every battle seen so far."""

    battles: int = 0                 # battles the species had the move in
    uses: int = 0
    damage_percentage: float = 0.0   # summed % of the targets' max HP


class PkmnGCA:
    """Runs battles between teams in a pool of worker processes.

    The pool is created on first use and reused by every
    ``calculate_fitness`` call: call ``close()`` when done, or use the
    instance as a context manager (``with PkmnGCA(...) as gca: ...``).
    """

    _battles_per_simulation: int = 1

    _battle_agent_a: MonteCarloAgent
    _battle_agent_b: MonteCarloAgent

    def __init__(
        self,
        battles_per_simulation: int = 1,
        seed: Optional[int] = None,
        mutation_chance: float = 0.1,
        battle_log_dir: Optional[str | Path] = None,
    ) -> None:
        if not 0.0 <= mutation_chance <= 1.0:
            raise ValueError(f"mutation_chance must be in [0, 1], got {mutation_chance}")
        self._battles_per_simulation = battles_per_simulation
        # Chance, per Pokémon of a child team, that a mutation happens to it
        # (see ``breed``).
        self.mutation_chance = mutation_chance
        # Every battle is saved here as ``<battle_id>.json`` (see
        # ``battle_record.py``); ``None`` saves nothing. Can be changed
        # between ``calculate_fitness`` calls.
        self.battle_log_dir = None if battle_log_dir is None else Path(battle_log_dir)
        # Draws one seed per battle: battles differ from each other, and the
        # whole run is reproducible when ``seed`` is given.
        self._rng = random.Random(seed)
        self._executor: Optional[ProcessPoolExecutor] = None
        # (species name, move name) -> how that move did, from every battle
        # ``calculate_fitness`` ran. Guides which move a mutation replaces.
        self._move_records: dict[tuple[str, str], _MoveRecord] = {}

    # ---- worker pool -----------------------------------------------------

    def _get_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor()
        return self._executor

    def close(self) -> None:
        """Shut the worker pool down."""
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def __enter__(self) -> "PkmnGCA":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __getstate__(self) -> dict:
        # ``self`` is pickled into the workers along with
        # ``self._simulate_battle``; the pool can't (and needn't) go with it.
        state = self.__dict__.copy()
        state["_executor"] = None
        # Only the parent process uses the move records: don't ship them to
        # the workers with every battle.
        state["_move_records"] = {}
        return state

    def generate_random_team(self) -> PokemonTeam:
        """Three random Pokémon of three different species."""
        database = get_database()
        species_ids = self._rng.sample(database.species_ids, 3)
        first, second, third = (
            database.build(database.species[species_id], rng=self._rng)
            for species_id in species_ids
        )
        return first, second, third

    # ---- breeding --------------------------------------------------------

    def breed(self, parent_a: PokemonTeam, parent_b: PokemonTeam) -> PokemonTeam:
        """A child team made from two parent teams.

        1. Crossover: the child takes 3 different species, drawn at random
           from all the species the parents use (3 to 6 of them).
        2. A species both parents use gets 4 moves drawn from the moves the
           two parents' Pokémon of that species have (fewer if they share
           moves and know fewer than 4 different ones). A species only one
           parent uses keeps that parent's moves.
        3. Mutation: each child Pokémon mutates with probability
           ``mutation_chance``. Half the time it's replaced by a new species
           not in the team, with random moves; otherwise one of its moves is
           replaced by another move from its learnset, the less useful moves
           being the likelier to go (see ``move_usefulness``).

        The child's Pokémon are new objects with full HP and PP: the parents
        are never changed.
        """
        database = get_database()
        by_name = _species_by_name()

        # Each species' moves across both parents, without duplicates, in
        # the order the parents list them.
        moves_by_species: dict[str, list[str]] = {}
        for pokemon in (*parent_a, *parent_b):
            known = moves_by_species.setdefault(pokemon.name, [])
            known.extend(m.name for m in pokemon.moves if m.name not in known)

        chosen = self._rng.sample(list(moves_by_species), 3)
        child: list[Pokemon] = []
        for name in chosen:
            moves = moves_by_species[name]
            if len(moves) > 4:
                # Same species in both parents: a mix of their moves.
                moves = self._rng.sample(moves, 4)
            child.append(database.build(by_name[name], move_names=moves))

        for slot, pokemon in enumerate(child):
            if self._rng.random() < self.mutation_chance:
                child[slot] = self._mutate(pokemon, child)

        first, second, third = child
        return first, second, third

    # ---- move usefulness --------------------------------------------------

    # A damaging move is fully useful once it deals this much damage per
    # battle, in % of the targets' max HP (100 = one full HP bar).
    DAMAGE_FOR_FULL_USEFULNESS = 100.0
    # A status move is fully useful once it's used this many times per battle.
    STATUS_USES_FOR_FULL_USEFULNESS = 1.0
    # Usefulness of a move no battle has shown yet (e.g. one a mutation added).
    UNKNOWN_USEFULNESS = 0.5
    # Mutation weight of a fully useful move (a useless one has 1.0): useful
    # moves can still be replaced, just much less often.
    MIN_MUTATION_WEIGHT = 0.1

    def _record_moves(self, battle: BattleStatistics) -> None:
        """Add one battle's move statistics (both teams) to the records."""
        for status in (*battle.player_a_team, *battle.player_b_team):
            for move in status.moves:
                record = self._move_records.setdefault((status.name, move.name), _MoveRecord())
                record.battles += 1
                record.uses += move.times_used
                record.damage_percentage += move.total_percentage_damage_contribution

    def move_usefulness(self, species_name: str, move: Move) -> float:
        """How useful ``move`` has been for ``species_name``, from 0 to 1.

        Physical and Special moves: average damage contribution per battle,
        relative to ``DAMAGE_FOR_FULL_USEFULNESS``. Status moves: average
        uses per battle, relative to ``STATUS_USES_FOR_FULL_USEFULNESS``.
        """
        record = self._move_records.get((species_name, move.name))
        if record is None or record.battles == 0:
            return self.UNKNOWN_USEFULNESS
        if move.category is MoveCategory.STATUS:
            ratio = record.uses / record.battles / self.STATUS_USES_FOR_FULL_USEFULNESS
        else:
            ratio = record.damage_percentage / record.battles / self.DAMAGE_FOR_FULL_USEFULNESS
        return min(1.0, ratio)

    def _mutation_weight(self, species_name: str, move: Move) -> float:
        """Relative chance of ``move`` being the one a mutation replaces."""
        usefulness = self.move_usefulness(species_name, move)
        return 1.0 - (1.0 - self.MIN_MUTATION_WEIGHT) * usefulness

    def _mutate(self, pokemon: Pokemon, team: list[Pokemon]) -> Pokemon:
        """``pokemon`` after one random mutation (see ``breed``).

        A move mutation favours replacing the less useful moves (see
        ``move_usefulness``).
        """
        database = get_database()
        species = _species_by_name()[pokemon.name]
        known = [m.name for m in pokemon.moves]
        new_moves = [m.name for m in species.usable_moves if m.name not in known]

        if self._rng.random() < 0.5 or not new_moves:
            # New species, not already in the team.
            in_team = {p.name for p in team}
            candidates = [s for s in database.species.values() if s.name not in in_team]
            return database.build(self._rng.choice(candidates), rng=self._rng)

        # Swap one move for a learnable one it doesn't know yet, the less
        # useful moves being the likelier to go.
        weights = [self._mutation_weight(pokemon.name, m) for m in pokemon.moves]
        slot = self._rng.choices(range(len(known)), weights=weights)[0]
        known[slot] = self._rng.choice(new_moves)
        return database.build(species, move_names=known)

    @staticmethod
    def fitness_score(player: str, battles: list[BattleStatistics]) -> float:
        """Selection score of a team: the share of its battles it won,
        ``player`` ("p1" / "p2") being the side it played on."""
        return PokemonAvgStatistics(battles, player=player).win_rate

    def calculate_fitness(self, team_a: PokemonTeam, team_b: PokemonTeam) -> list[BattleStatistics]:
        battles: list[BattleStatistics] = []

        self._battle_agent_a = MonteCarloAgent(
            FieldSide(pokemon=list(team_a), active_index=0),
            max_turns=2,
        )
        self._battle_agent_b = MonteCarloAgent(
            FieldSide(pokemon=list(team_b), active_index=0),
            max_turns=2,
        )
        
        executor = self._get_executor()
        futures = [
            executor.submit(
                self._simulate_battle, self._battle_agent_a, self._battle_agent_b,
                battle_max_turns=100, seed=self._rng.randrange(2**32),
                simulation_id=i+1, battle_id=new_battle_id(),
            )
            for i in range(self._battles_per_simulation)
        ]
        for future in as_completed(futures):
            statistics = future.result()
            battles.append(statistics)
            self._record_moves(statistics)

        return battles

    def _simulate_battle(self, 
        player_1: MonteCarloAgent, 
        player_2: MonteCarloAgent,
        battle_max_turns: int = 100,
        seed: Optional[int] = None,
        simulation_id: int = os.getpid(),
        battle_id: Optional[str] = None,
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

        player_1.field_side.reset_to_battle_start()
        player_2.field_side.reset_to_battle_start()

        # Every task gets a pickled copy of the same agents, RNG state
        # included: reseed them so each battle's rollouts differ.
        rng = random.Random(seed)
        player_1._rng.seed(rng.randrange(2**32))
        player_2._rng.seed(rng.randrange(2**32))

        player_1_side = player_1.field_side
        player_2_side = player_2.field_side

        battle_log = BattleStatistics(player_a=player_1_side, player_b=player_2_side)
        battle_log.battle_id = battle_id
        record: Optional[BattleRecord] = None
        if battle_id is not None and self.battle_log_dir is not None:
            record = BattleRecord.from_teams(battle_id, player_1_side.pokemon, player_2_side.pokemon)

        print(f"\t\tStarting simulation {simulation_id} of {self._battles_per_simulation}...")

        for turn in range(0, battle_max_turns):
            player_1_action = player_1.choose_action(player_2_side)
            player_2_action = player_2.choose_action(player_1_side)

            turn_solved = resolve_turn_sampled(player_1_side, player_2_side, player_1_action, player_2_action, rng=rng, turn=turn)
            if not turn_solved:
                break

            player_1_side, player_2_side, _, turn_log = turn_solved

            if turn_log:
                battle_log.apply_turn(turn_log)
                if record is not None:
                    record.turns.append(turn_log)

            player_1.field_side = player_1_side
            player_2.field_side = player_2_side

            winner = _winner(
                player_1_side, player_2_side, "p1", "p2"
            )

            if winner is not None:
                battle_log.finish(winner)
                break

        if record is not None:
            record.winner = battle_log.winner
            record.save(self.battle_log_dir)

        print(f"\t\tFinished simulation {simulation_id} of {self._battles_per_simulation}")

        return battle_log
