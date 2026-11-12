import random
from time import perf_counter
from typing import Callable

from src.base_solver import BaseSolver
from src.local_search import LocalSearch
from src.utils import cycle_cost

PROGRESS_INTERVAL = 40


class MultipleStartLocalSearch(BaseSolver):
    """Run steepest local search from multiple random initial cycles."""

    def __init__(
        self,
        distances: list[list[int]],
        costs: list[int],
        iterations: int = 400,
        rng: random.Random | None = None,
        progress_callback: Callable[[int, int, int, int], None] | None = None,
    ):
        super().__init__(distances, costs)
        if iterations < 1:
            raise ValueError("The number of MSLS iterations must be positive")
        self.iterations = iterations
        self.rng = rng or random.Random()
        self.progress_callback = progress_callback
        self.local_search = LocalSearch(
            distances,
            costs,
            search_type="delta-list",
            intra_route_move="edges",
            starting_solution="random",
            rng=self.rng,
            candidate_list_size=10,
        )

    def generate_cycle(self, init_point: int) -> list[int]:
        if init_point < 0 or init_point >= self.n:
            raise IndexError("Starting point is outside the instance")

        best_cycle = None
        best_cost = None
        for iteration in range(1, self.iterations + 1):
            initial_cycle = self.rng.sample(range(self.n), self.cycle_length)
            cycle = self.local_search.improve_cycle(initial_cycle)
            cost = cycle_cost(self.distances, self.costs, cycle)
            if best_cost is None or cost < best_cost:
                best_cycle, best_cost = cycle, cost
            if self.progress_callback and (
                iteration % PROGRESS_INTERVAL == 0 or iteration == self.iterations
            ):
                self.progress_callback(
                    init_point + 1, iteration, self.iterations, best_cost
                )
        if best_cycle is None:
            raise RuntimeError("MSLS did not produce a cycle")
        return best_cycle


class IteratedLocalSearch(BaseSolver):
    """Iterate steepest local search and a four-segment perturbation."""

    def __init__(
        self,
        distances: list[list[int]],
        costs: list[int],
        time_limit: float,
        rng: random.Random | None = None,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ):
        super().__init__(distances, costs)
        if time_limit <= 0:
            raise ValueError("The ILS time limit must be positive")
        if self.cycle_length < 4:
            raise ValueError("ILS requires cycles of at least four nodes")
        self.time_limit = time_limit
        self.rng = rng or random.Random()
        self.progress_callback = progress_callback
        self.local_search = LocalSearch(
            distances,
            costs,
            search_type="delta-list",
            intra_route_move="edges",
            starting_solution="random",
            rng=self.rng,
            candidate_list_size=10,
        )
        self._local_search_run_counts: list[int] = []

    def generate_cycle(self, init_point: int) -> list[int]:
        if init_point < 0 or init_point >= self.n:
            raise IndexError("Starting point is outside the instance")

        started_at = perf_counter()
        cycle = self.rng.sample(range(self.n), self.cycle_length)
        cycle = self.local_search.improve_cycle(cycle)
        best_cycle = list(cycle)
        best_cost = cycle_cost(self.distances, self.costs, cycle)
        local_search_runs = 1

        while perf_counter() - started_at < self.time_limit:
            cycle = self.local_search.improve_cycle(self._perturb(cycle))
            local_search_runs += 1
            cost = cycle_cost(self.distances, self.costs, cycle)
            if cost < best_cost:
                best_cycle, best_cost = list(cycle), cost
            if self.progress_callback and local_search_runs % PROGRESS_INTERVAL == 0:
                self.progress_callback(init_point + 1, local_search_runs, best_cost)

        self._local_search_run_counts.append(local_search_runs)
        return best_cycle

    def get_statistics(
        self,
        runs: int = 200,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        self._local_search_run_counts = []
        result = super().get_statistics(runs, progress_callback)
        result.average_local_search_runs = sum(self._local_search_run_counts) / runs
        return result

    def _perturb(self, cycle: list[int]) -> list[int]:
        first, second, third = sorted(self.rng.sample(range(1, len(cycle)), 3))
        first_segment = cycle[:first]
        second_segment = cycle[first:second]
        third_segment = cycle[second:third]
        fourth_segment = cycle[third:]
        return first_segment + third_segment + second_segment + fourth_segment
