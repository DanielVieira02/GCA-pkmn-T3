from abc import abstractmethod
from typing import Callable, Generic, TypeVar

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
        log=False
    ) -> None:
        super().__init__()
        self.generate_random_sample = generate_random_sample
        self.calculate_fitness = calculate_fitness
        self.log = log

    def _log(self, message: str) -> None:
        if self.log:
            print(message)

    def _generate_initial_random_population(self, size: int):
        population: list[T] = []

        for i in range(0, size):
            population.append(self.generate_random_sample())

        return population

    def initial_random_population(self, size: int) -> None:
        self._log("Generating random population for Population A...")
        self._population_a = self._generate_initial_random_population(size)
        self._log("Generating random population for Population B...")
        self._population_b = self._generate_initial_random_population(size)

    def run_fitness(self) -> dict[tuple[int, int], K]:
        fitness_results = {}

        self._log("Starting fitness calculation!")

        for i in range(0, len(self._population_a)):
            for k in range(0, len(self._population_b)):
                self._log(f"\tIndividual {i} vs. Individual {k}")
                result = self.calculate_fitness(self._population_a[i], self._population_b[k])
                fitness_results[(i,k)] = result

        self._log("Finished fitness calculation!")

        return fitness_results