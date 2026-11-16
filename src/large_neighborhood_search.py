import random
from time import perf_counter
from typing import Callable, Literal

from src.base_solver import BaseSolver
from src.greedy_regret import Greedy2RegretCycle
from src.local_search import LocalSearch
from src.utils import cycle_cost

DestroyOperator = Literal["random-nodes", "single-subpath", "multiple-subpaths"]


class LargeNeighborhoodSearch(BaseSolver):
    """Time-bounded destroy-and-repair search over closed cycles."""

    def __init__(
        self,
        distances: list[list[int]],
        costs: list[int],
        time_limit: float,
        destroy_operator: DestroyOperator,
        use_local_search: bool,
        repair_solver: BaseSolver | None = None,
        rng: random.Random | None = None,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ):
        super().__init__(distances, costs)
        if time_limit <= 0:
            raise ValueError("The LNS time limit must be positive")
        if destroy_operator not in (
            "random-nodes",
            "single-subpath",
            "multiple-subpaths",
        ):
            raise ValueError(f"Unsupported destroy operator: {destroy_operator}")
        if self.cycle_length < 2:
            raise ValueError("LNS requires cycles of at least two nodes")

        self.time_limit = time_limit
        self.destroy_operator = destroy_operator
        self.use_local_search = use_local_search
        self.rng = rng or random.Random()
        self.progress_callback = progress_callback
        self.repair_solver = repair_solver or Greedy2RegretCycle(distances, costs)
        if not callable(getattr(self.repair_solver, "repair_cycle", None)):
            raise TypeError("The LNS repair solver must implement repair_cycle")
        self.local_search = LocalSearch(
            distances,
            costs,
            search_type="delta-list",
            intra_route_move="edges",
            starting_solution="random",
            rng=self.rng,
            candidate_list_size=10,
        )
        self._iteration_counts: list[int] = []

    def generate_cycle(self, init_point: int) -> list[int]:
        if init_point < 0 or init_point >= self.n:
            raise IndexError("Starting point is outside the instance")

        started_at = perf_counter()
        cycle = self.rng.sample(range(self.n), self.cycle_length)
        cycle = self.local_search.improve_cycle(cycle)
        best_cycle = list(cycle)
        best_cost = cycle_cost(self.distances, self.costs, cycle)
        iterations = 0

        while iterations == 0 or perf_counter() - started_at < self.time_limit:
            partial_cycle = self._destroy(cycle)
            candidate = self.repair_solver.repair_cycle(
                partial_cycle, self.cycle_length
            )
            self._validate_repaired_cycle(candidate)
            if self.use_local_search:
                candidate = self.local_search.improve_cycle(candidate)

            candidate_cost = cycle_cost(self.distances, self.costs, candidate)
            if candidate_cost < best_cost:
                cycle = list(candidate)
                best_cycle, best_cost = list(candidate), candidate_cost

            iterations += 1
            if self.progress_callback and iterations % 40 == 0:
                self.progress_callback(init_point + 1, iterations, best_cost)

        self._iteration_counts.append(iterations)
        if self.progress_callback:
            self.progress_callback(init_point + 1, iterations, best_cost)
        return best_cycle

    def get_statistics(
        self,
        runs: int = 200,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        self._iteration_counts = []
        result = super().get_statistics(runs, progress_callback)
        result.average_main_loop_iterations = sum(self._iteration_counts) / runs
        return result

    def _destroy(self, cycle: list[int]) -> list[int]:
        size = len(cycle)
        removal_count = min(size - 1, max(1, round(size * 0.3)))
        removed = set()

        if self.destroy_operator == "random-nodes":
            removed.update(self.rng.sample(range(size), removal_count))
        elif self.destroy_operator == "single-subpath":
            start = self.rng.randrange(size)
            removed.update((start + offset) % size for offset in range(removal_count))
        else:
            segment_count = min(
                self.rng.randint(3, 5), removal_count, size - removal_count
            )
            removed_lengths = self._positive_partition(removal_count, segment_count)
            retained_lengths = self._positive_partition(
                size - removal_count, segment_count
            )
            position = self.rng.randrange(size)
            for removed_length, retained_length in zip(
                removed_lengths, retained_lengths
            ):
                removed.update(
                    (position + offset) % size for offset in range(removed_length)
                )
                position = (position + removed_length + retained_length) % size

        return [node for index, node in enumerate(cycle) if index not in removed]

    def _positive_partition(self, total: int, parts: int) -> list[int]:
        cuts = sorted(self.rng.sample(range(1, total), parts - 1))
        bounds = [0, *cuts, total]
        return [end - start for start, end in zip(bounds, bounds[1:])]

    def _validate_repaired_cycle(self, cycle: list[int]) -> None:
        if len(cycle) != self.cycle_length or len(set(cycle)) != self.cycle_length:
            raise ValueError("The LNS repair solver returned an invalid cycle")
        if any(node < 0 or node >= self.n for node in cycle):
            raise ValueError("The LNS repair solver returned an invalid node")
