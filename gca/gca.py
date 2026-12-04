from abc import abstractmethod
import random
import time
from typing import Callable, Generic, Optional, Sequence, TypeVar

from classes.pokemon import Pokemon
from utils import create_random_pokemon

T = TypeVar("T")
K = TypeVar("K")
class GeneticCompetitiveAlgorithm(Generic[T, K]):
    _population_a: list[T] = []
    _population_b: list[T] = []
    _logging = False

    def __init__(self,
        generate_random_sample: Callable[[], T],
        calculate_fitness: Callable[[T, T], K],
        fitness_score: Callable[[str, K], float],
        breed: Callable[[T, T], T],
        log=False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.generate_random_sample = generate_random_sample
        self.calculate_fitness = calculate_fitness
        # Turns an individual's fitness results into the number selection
        # uses: called with the population ("p1" or "p2") and the results
        # ``run_calculate_fitness`` collected for that individual. Must be
        # >= 0, higher is better.
        self.fitness_score = fitness_score
        # Makes one child from two parents of the same population.
        self.breed = breed
        self.log = log
        self._fitness_results: dict[tuple[str, int], K] = {}
        # Drives selection and parent pairing; pass ``seed`` for
        # reproducible runs.
        self._rng = random.Random(seed)
        self._mating_pool_a: list[T] = []
        self._mating_pool_b: list[T] = []

    @property
    def population_a(self) -> list[T]:
        """The current Population A (a copy of the list)."""
        return list(self._population_a)

    @property
    def population_b(self) -> list[T]:
        """The current Population B (a copy of the list)."""
        return list(self._population_b)

    def _log(self, message: str) -> None:
        if self.log:
            print(message)

    def _generate_initial_random_population(self, size: int):
        population: list[T] = []

        for _ in range(0, size):
            population.append(self.generate_random_sample())

        return population

    def initial_random_population(self, size: int) -> None:
        self._log("Generating random population for Population A...")
        self._population_a = self._generate_initial_random_population(size)
        self._log("Generating random population for Population B...")
        self._population_b = self._generate_initial_random_population(size)

    def breed_new_generation(
        self,
        mating_pool_a: Optional[list[T]] = None,
        mating_pool_b: Optional[list[T]] = None,
    ) -> tuple[list[T], list[T]]:
        """Replace both populations with children bred from the mating pools.

        Each population breeds only within its own pool: A's children come
        from two parents of ``mating_pool_a`` and B's from ``mating_pool_b``.
        Every child gets two different pool entries as parents, picked at
        random (the same individual can still be both, when selection put
        it in the pool more than once). Each population keeps its size.

        The pools default to the ones the last ``select_mating_pool`` call
        made. The fitness results of the old generation are discarded, so
        ``run_calculate_fitness`` must run again before the next selection.
        Returns ``(population_a, population_b)``.
        """
        if mating_pool_a is None:
            mating_pool_a = self._mating_pool_a
        if mating_pool_b is None:
            mating_pool_b = self._mating_pool_b

        self._log("Breeding new generation for Population A...")
        self._population_a = self._breed_population(mating_pool_a, len(self._population_a))
        self._log("Breeding new generation for Population B...")
        self._population_b = self._breed_population(mating_pool_b, len(self._population_b))

        self._fitness_results = {}
        self._mating_pool_a = []
        self._mating_pool_b = []
        return self._population_a, self._population_b

    def _breed_population(self, mating_pool: Sequence[T], size: int) -> list[T]:
        """``size`` children, each from two random entries of ``mating_pool``."""
        if not mating_pool:
            raise ValueError("the mating pool is empty: call select_mating_pool() first")
        children: list[T] = []
        for _ in range(size):
            if len(mating_pool) >= 2:
                parent_a, parent_b = self._rng.sample(mating_pool, 2)
            else:
                parent_a = parent_b = mating_pool[0]
            children.append(self.breed(parent_a, parent_b))
        return children

    def run_calculate_fitness(self) -> dict[tuple[str, int], K]:
        fitness_results = {}

        time_elapsed: list[float] = []
        self._log("Starting fitness calculation!")

        for i in range(0, len(self._population_a)):
            for k in range(0, len(self._population_b)):
                start = time.time()
                self._log(f"\tIndividual {i} vs. Individual {k}")
                result = self.calculate_fitness(self._population_a[i], self._population_b[k])
                total = time.time() - start
                self._log(f"\t\t- Ended in {total}s")
                time_elapsed.append(total)

                if ("p1", i) not in fitness_results:
                    fitness_results[("p1", i)] = []
                fitness_results[("p1", i)] += result
                if ("p2", k) not in fitness_results:
                    fitness_results[("p2", k)] = []
                fitness_results[("p2", k)] += result

        self._log("Finished fitness calculation!")
        self._log(f"Average time per simulation: {sum(time_elapsed) / len(time_elapsed)}s")
        self._log(f"Longest run: {max(time_elapsed)}s")

        self._fitness_results = fitness_results
        return fitness_results

    # ---- selection -------------------------------------------------------

    def select_mating_pool(
        self,
        pool_size: Optional[int] = None,
    ) -> tuple[list[T], list[T]]:
        """Fitness proportionate (roulette wheel) selection, done separately
        for each population, from the results of the last
        ``run_calculate_fitness`` call scored with ``fitness_score``.

        Each slot of a pool is drawn independently (with replacement), an
        individual being picked with probability ``score / sum(scores)`` of
        its own population, so strong individuals can appear several times
        and weak ones not at all. ``pool_size`` defaults to the population
        size. Returns ``(mating_pool_a, mating_pool_b)``, also kept on the
        instance.
        """
        if not self._fitness_results:
            raise RuntimeError("run_calculate_fitness() must be called before selection")
        fitness = {
            key: self.fitness_score(key[0], results)
            for key, results in self._fitness_results.items()
        }
        self._log("Selecting mating pools (fitness proportionate)...")
        self._mating_pool_a = self._fitness_proportionate_selection(
            self._population_a,
            [fitness[("p1", i)] for i in range(len(self._population_a))],
            pool_size,
        )
        self._mating_pool_b = self._fitness_proportionate_selection(
            self._population_b,
            [fitness[("p2", k)] for k in range(len(self._population_b))],
            pool_size,
        )
        return self._mating_pool_a, self._mating_pool_b

    def _fitness_proportionate_selection(
        self,
        population: Sequence[T],
        scores: Sequence[float],
        pool_size: Optional[int] = None,
    ) -> list[T]:
        if not population:
            return []
        if len(scores) != len(population):
            raise ValueError("one score per individual is required")
        if any(score < 0 for score in scores):
            raise ValueError("fitness proportionate selection needs scores >= 0")
        size = len(population) if pool_size is None else pool_size

        total = sum(scores)
        if total == 0:
            # Nobody scored: every individual is equally likely.
            return self._rng.choices(population, k=size)
        return self._rng.choices(population, weights=scores, k=size)
