import random
from time import perf_counter
from typing import Callable, Literal

from src.base_solver import BaseSolver
from src.greedy_regret import Greedy2RegretCycle
from src.local_search import LocalSearch
from src.utils import cycle_cost

RecombinationOperator = Literal["common-subpaths", "preserve-parent-order"]


class HybridEvolutionaryAlgorithm(BaseSolver):
    """Steady-state evolutionary search over locally improved cycles."""

    def __init__(
        self,
        distances: list[list[int]],
        costs: list[int],
        time_limit: float,
        recombination_operator: RecombinationOperator,
        use_local_search: bool = True,
        population_size: int = 20,
        rng: random.Random | None = None,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ):
        super().__init__(distances, costs)
        if time_limit <= 0:
            raise ValueError("The evolutionary search time limit must be positive")
        if recombination_operator not in (
            "common-subpaths",
            "preserve-parent-order",
        ):
            raise ValueError(
                f"Unsupported recombination operator: {recombination_operator}"
            )
        if not use_local_search and recombination_operator != "preserve-parent-order":
            raise ValueError(
                "Local search can only be disabled with preserve-parent-order"
            )
        if population_size < 2:
            raise ValueError("The population must contain at least two solutions")
        if self.cycle_length < 2:
            raise ValueError("The evolutionary algorithm requires at least two nodes")

        self.time_limit = time_limit
        self.recombination_operator = recombination_operator
        self.use_local_search = use_local_search
        self.population_size = population_size
        self.rng = rng or random.Random()
        self.progress_callback = progress_callback
        self.repair_solver = Greedy2RegretCycle(distances, costs)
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
        population = self._initialize_population()
        iterations = 0

        while iterations == 0 or perf_counter() - started_at < self.time_limit:
            first, second = self.rng.sample(population, 2)
            child = self._recombine(first[0], second[0])
            if self.use_local_search:
                child = self.local_search.improve_cycle(child)
            self._insert_if_elite(population, child)

            iterations += 1
            if self.progress_callback and iterations % 40 == 0:
                self.progress_callback(init_point + 1, iterations, population[0][1])

        self._iteration_counts.append(iterations)
        if self.progress_callback:
            self.progress_callback(init_point + 1, iterations, population[0][1])
        return list(population[0][0])

    def get_statistics(
        self,
        runs: int = 200,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        self._iteration_counts = []
        result = super().get_statistics(runs, progress_callback)
        result.average_main_loop_iterations = sum(self._iteration_counts) / runs
        return result

    def _initialize_population(self) -> list[tuple[list[int], int]]:
        population: list[tuple[list[int], int]] = []
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        max_attempts = self.population_size * 100

        while len(population) < self.population_size and attempts < max_attempts:
            cycle = self.rng.sample(range(self.n), self.cycle_length)
            cycle = self.local_search.improve_cycle(cycle)
            key = self._canonical_cycle(cycle)
            attempts += 1
            if key in seen:
                continue
            seen.add(key)
            population.append((cycle, cycle_cost(self.distances, self.costs, cycle)))

        if len(population) != self.population_size:
            raise RuntimeError(
                "Could not initialize a population of "
                f"{self.population_size} unique locally improved cycles "
                f"after {max_attempts} attempts"
            )

        population.sort(key=lambda member: member[1])
        return population

    def _recombine(self, first: list[int], second: list[int]) -> list[int]:
        if self.recombination_operator == "common-subpaths":
            return self._recombine_common_subpaths(first, second)
        return self._recombine_preserving_order(first, second)

    def _recombine_common_subpaths(
        self, first: list[int], second: list[int]
    ) -> list[int]:
        first_nodes, second_nodes = set(first), set(second)
        common_nodes = first_nodes & second_nodes
        selected_nodes = set(common_nodes)
        available = list((set(range(self.n)) - selected_nodes))
        self.rng.shuffle(available)
        selected_nodes.update(available[: self.cycle_length - len(selected_nodes)])

        common_edges = self._cycle_edges(first) & self._cycle_edges(second)
        adjacency = {node: set() for node in selected_nodes}
        for left, right in common_edges:
            if left in selected_nodes and right in selected_nodes:
                adjacency[left].add(right)
                adjacency[right].add(left)

        paths = self._subpaths(adjacency)
        self.rng.shuffle(paths)
        cycle: list[int] = []
        for path in paths:
            if self.rng.randrange(2):
                path.reverse()
            cycle.extend(path)

        if len(cycle) != self.cycle_length or len(set(cycle)) != self.cycle_length:
            raise RuntimeError("Common-subpath recombination produced an invalid cycle")
        return cycle

    def _recombine_preserving_order(
        self, first: list[int], second: list[int]
    ) -> list[int]:
        starting_parent, other_parent = (
            (first, second) if self.rng.randrange(2) == 0 else (second, first)
        )
        common_nodes = set(starting_parent) & set(other_parent)
        partial_cycle = [node for node in starting_parent if node in common_nodes]
        if not partial_cycle:
            partial_cycle = [self.rng.randrange(self.n)]
        return self.repair_solver.repair_cycle(partial_cycle, self.cycle_length)

    def _insert_if_elite(
        self, population: list[tuple[list[int], int]], cycle: list[int]
    ) -> None:
        key = self._canonical_cycle(cycle)
        if any(self._canonical_cycle(member[0]) == key for member in population):
            return

        objective = cycle_cost(self.distances, self.costs, cycle)
        if objective >= population[-1][1]:
            return

        population.pop()
        population.append((cycle, objective))
        population.sort(key=lambda member: member[1])

    def _subpaths(self, adjacency: dict[int, set[int]]) -> list[list[int]]:
        paths = []
        unseen = set(adjacency)
        while unseen:
            root = self.rng.choice(tuple(unseen))
            component = set()
            stack = [root]
            while stack:
                node = stack.pop()
                if node in component:
                    continue
                component.add(node)
                stack.extend(adjacency[node] - component)
            unseen.difference_update(component)

            endpoints = [node for node in component if len(adjacency[node]) < 2]
            if endpoints:
                start = self.rng.choice(endpoints)
                path = self._walk_path(start, adjacency)
            else:
                start = self.rng.choice(tuple(component))
                neighbor = self.rng.choice(tuple(adjacency[start]))
                path = self._walk_cycle(start, neighbor, adjacency)
            paths.append(path)
        return paths

    @staticmethod
    def _walk_path(start: int, adjacency: dict[int, set[int]]) -> list[int]:
        path = [start]
        previous = None
        current = start
        while True:
            following = adjacency[current] - (
                {previous} if previous is not None else set()
            )
            if not following:
                return path
            next_node = next(iter(following))
            if next_node in path:
                return path
            path.append(next_node)
            previous, current = current, next_node

    @staticmethod
    def _walk_cycle(
        start: int, neighbor: int, adjacency: dict[int, set[int]]
    ) -> list[int]:
        path = [start]
        previous, current = start, neighbor
        while current != start:
            path.append(current)
            following = adjacency[current] - {previous}
            if not following:
                break
            previous, current = current, next(iter(following))
        return path

    @staticmethod
    def _cycle_edges(cycle: list[int]) -> set[tuple[int, int]]:
        return {
            tuple(sorted((left, right)))
            for left, right in zip(cycle, cycle[1:] + cycle[:1])
        }

    @staticmethod
    def _canonical_cycle(cycle: list[int]) -> tuple[int, ...]:
        minimum = min(cycle)
        forward = cycle[cycle.index(minimum) :] + cycle[: cycle.index(minimum)]
        reversed_cycle = list(reversed(cycle))
        reverse_index = reversed_cycle.index(minimum)
        backward = reversed_cycle[reverse_index:] + reversed_cycle[:reverse_index]
        return tuple(min(forward, backward))
