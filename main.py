"""Runs the genetic competitive algorithm over random Pokémon teams.

    python main.py                  # run the GCA
    python main.py replay <id>      # HTML replay of a saved battle
    python main.py replay <id> -o my_replay.html

Every generation's team statistics are written to
``logs/run_<date>_<time>/generation_<n>.log``, listing the ids of each
team's battles; every battle is saved as
``logs/run_<date>_<time>/battles/<id>.json``.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from battle_record import BattleRecord, find_battle_record
from classes.info_classes import BattleStatistics, PokemonAvgStatistics
from gca.gca import GeneticCompetitiveAlgorithm
from gca.pkmn_gca_implementation import PkmnGCA, PokemonTeam

LOGS_DIR = Path(__file__).resolve().parent / "logs"
POPULATION_NAMES = {"p1": "A", "p2": "B"}


def write_generation_log(
    path: Path,
    generation: int,
    fitness: dict[tuple[str, int], PokemonAvgStatistics],
    populations: dict[str, list[PokemonTeam]],
    battles: dict[tuple[str, int], list[BattleStatistics]],
    elapsed: float,
) -> None:
    """One file with every team's statistics, best teams first."""
    ranked = sorted(fitness.items(), key=lambda item: item[1], reverse=True)
    with path.open("w", encoding="utf-8") as file:
        print(f"Generation {generation}", file=file)
        print(f"Fitness calculated in {elapsed:.2f}s", file=file)
        for (player, index), stats in ranked:
            team = populations[player][index]
            print("\n" + "=" * 142, file=file)
            print(
                f"Population {POPULATION_NAMES[player]} - team {index}: "
                + ", ".join(p.name for p in team),
                file=file,
            )
            ids = [b.battle_id for b in battles[(player, index)] if b.battle_id]
            if ids:
                print(f"Battle ids: {', '.join(ids)}", file=file)
            stats.log(file)


def run_gca() -> None:
    battles_per_individual = 8
    population_size = 3
    generations = 3

    run_dir = LOGS_DIR / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    pkmn_gca = PkmnGCA(
        battles_per_simulation=battles_per_individual,
        battle_log_dir=run_dir / "battles",
    )
    gca_runner = GeneticCompetitiveAlgorithm[PokemonTeam, list[BattleStatistics]](
        generate_random_sample=pkmn_gca.generate_random_team,
        calculate_fitness=pkmn_gca.calculate_fitness,
        fitness_score=pkmn_gca.fitness_score,
        breed=pkmn_gca.breed,
        log=True
    )

    gca_runner.initial_random_population(population_size)

    for generation in range(1, generations + 1):

        start = time.time()
        result = gca_runner.run_calculate_fitness()
        end = time.time()

        print(f"\nEnded in {end - start}s")

        fitness: dict[tuple[str, int], PokemonAvgStatistics] = {}
        for (p, i), r in result.items():
            fitness[(p, i)] = PokemonAvgStatistics(r, player=p)

        log_path = run_dir / f"generation_{generation:03d}.log"
        write_generation_log(
            log_path,
            generation,
            fitness,
            {"p1": gca_runner.population_a, "p2": gca_runner.population_b},
            result,
            end - start,
        )
        print(f"Generation {generation} statistics written to {log_path}")

        mating_pool_a, mating_pool_b = gca_runner.select_mating_pool()
        gca_runner.breed_new_generation(mating_pool_a, mating_pool_b)

    pkmn_gca.close()


def make_replay(battle_id: str, output: Optional[Path] = None) -> Path:
    """Write the HTML replay of the saved battle ``battle_id``; by default
    next to its log file, as ``<id>.html``."""
    record_path = find_battle_record(battle_id, LOGS_DIR)
    record = BattleRecord.load(record_path)
    return record.write_replay(output or record_path.with_suffix(".html"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("run", help="run the GCA (the default)")
    replay = commands.add_parser("replay", help="HTML replay of a saved battle")
    replay.add_argument("battle_id", help="id of the battle (see the generation logs)")
    replay.add_argument(
        "-o", "--output", type=Path,
        help="where to write the replay (default: next to the battle log)",
    )
    args = parser.parse_args()

    if args.command == "replay":
        try:
            path = make_replay(args.battle_id, args.output)
        except (FileNotFoundError, FileExistsError) as error:
            parser.exit(1, f"error: {error}\n")
        print(f"Replay written to {path}")
    else:
        run_gca()


if __name__ == "__main__":
    main()
