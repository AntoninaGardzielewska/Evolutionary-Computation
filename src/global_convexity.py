import logging
import math
import random
from collections import Counter
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt

from src.local_search import LocalSearch
from src.utils import cycle_cost

logger = logging.getLogger(__name__)

SIMILARITY_LABELS = {
    "average": "Average similarity to other local optima",
    "best_local_optimum": "Similarity to the best local optimum",
    "ils": "Similarity to the best ILS solution",
}
MEASURE_LABELS = {
    "common_edges": "Common edges",
    "common_nodes": "Common selected nodes",
}

SimilarityData = dict[str, dict[str, tuple[list[int], list[float], float]]]


def _cycle_edges(cycle: list[int]) -> frozenset[tuple[int, int]]:
    return frozenset(
        tuple(sorted((first, second)))
        for first, second in zip(cycle, cycle[1:] + cycle[:1])
    )


def _pearson_correlation(first: list[int], second: list[float]) -> float:
    if len(first) != len(second):
        raise ValueError("Pearson correlation requires paired values")
    if len(first) < 2:
        return math.nan

    first_mean = math.fsum(first) / len(first)
    second_mean = math.fsum(second) / len(second)
    first_centered = [value - first_mean for value in first]
    second_centered = [value - second_mean for value in second]
    first_norm = math.sqrt(math.fsum(value * value for value in first_centered))
    second_norm = math.sqrt(math.fsum(value * value for value in second_centered))
    if first_norm == 0 or second_norm == 0:
        return math.nan
    return math.fsum(
        left * right for left, right in zip(first_centered, second_centered)
    ) / (first_norm * second_norm)


def analyze_similarity(
    cycles: list[list[int]],
    objectives: list[int],
    ils_cycle: list[int],
) -> SimilarityData:
    """Calculate similarity series and Pearson coefficients for the three references."""
    if len(cycles) != len(objectives) or len(cycles) < 2:
        raise ValueError(
            "At least two cycles with matching objective values are required"
        )

    node_sets = [frozenset(cycle) for cycle in cycles]
    edge_sets = [_cycle_edges(cycle) for cycle in cycles]
    ils_nodes = frozenset(ils_cycle)
    ils_edges = _cycle_edges(ils_cycle)
    best_index = min(range(len(objectives)), key=objectives.__getitem__)
    node_counts = Counter(node for nodes in node_sets for node in nodes)
    edge_counts = Counter(edge for edges in edge_sets for edge in edges)

    average_nodes = [
        (sum(node_counts[node] for node in nodes) - len(nodes)) / (len(cycles) - 1)
        for nodes in node_sets
    ]
    average_edges = [
        (sum(edge_counts[edge] for edge in edges) - len(edges)) / (len(cycles) - 1)
        for edges in edge_sets
    ]
    all_indices = list(range(len(cycles)))
    best_indices = [index for index in all_indices if index != best_index]
    ils_indices = [
        index
        for index in all_indices
        if node_sets[index] != ils_nodes or edge_sets[index] != ils_edges
    ]
    if not ils_indices:
        raise ValueError("Cannot calculate ILS similarity: every local optimum is ILS")

    def reference_values(
        indices: list[int], reference_nodes: frozenset[int], reference_edges: frozenset
    ) -> tuple[list[int], list[float], list[float]]:
        return (
            [objectives[index] for index in indices],
            [float(len(node_sets[index] & reference_nodes)) for index in indices],
            [float(len(edge_sets[index] & reference_edges)) for index in indices],
        )

    best_objectives, best_nodes, best_edges = reference_values(
        best_indices, node_sets[best_index], edge_sets[best_index]
    )
    ils_objectives, ils_similarity_nodes, ils_similarity_edges = reference_values(
        ils_indices, ils_nodes, ils_edges
    )
    series = {
        "average": {
            "common_edges": (objectives, average_edges),
            "common_nodes": (objectives, average_nodes),
        },
        "best_local_optimum": {
            "common_edges": (best_objectives, best_edges),
            "common_nodes": (best_objectives, best_nodes),
        },
        "ils": {
            "common_edges": (ils_objectives, ils_similarity_edges),
            "common_nodes": (ils_objectives, ils_similarity_nodes),
        },
    }

    results: SimilarityData = {}
    for similarity_name, measures in series.items():
        results[similarity_name] = {}
        for measure_name, (x_values, y_values) in measures.items():
            results[similarity_name][measure_name] = (
                x_values,
                y_values,
                _pearson_correlation(x_values, y_values),
            )
    return results


def generate_local_optima(
    distances: list[list[int]],
    costs: list[int],
    count: int = 1000,
    seed: int = 42,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[list[int]], list[int]]:
    if count < 2:
        raise ValueError("At least two local optima are required")

    rng = random.Random(seed)
    local_search = LocalSearch(
        distances,
        costs,
        search_type="greedy",
        intra_route_move="edges",
        starting_solution="random",
        rng=rng,
    )
    cycles = []
    objectives = []
    cycle_length = local_search.cycle_length
    for index in range(count):
        initial_cycle = rng.sample(range(len(costs)), cycle_length)
        cycle = local_search.improve_cycle(initial_cycle)
        cycles.append(cycle)
        objectives.append(cycle_cost(distances, costs, cycle))
        completed = index + 1
        if progress_callback and (completed % 100 == 0 or completed == count):
            progress_callback(completed, count)
    return cycles, objectives


def plot_global_convexity(
    instance_name: str,
    cycles: list[list[int]],
    objectives: list[int],
    ils_cycle: list[int],
    output_dir: str | Path,
) -> SimilarityData:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results = analyze_similarity(cycles, objectives, ils_cycle)
    for similarity_name, measures in results.items():
        for measure_name, (x_values, y_values, correlation) in measures.items():
            figure, axis = plt.subplots(figsize=(8, 6))
            axis.scatter(x_values, y_values, alpha=0.55, s=14)
            correlation_label = (
                f"{correlation:.4f}" if math.isfinite(correlation) else "undefined"
            )
            axis.set_title(
                f"{instance_name}: {SIMILARITY_LABELS[similarity_name]}\n"
                f"{MEASURE_LABELS[measure_name]} (Pearson r = {correlation_label})"
            )
            axis.set_xlabel("Objective function value")
            axis.set_ylabel(MEASURE_LABELS[measure_name])
            figure.tight_layout()
            figure.savefig(
                output_path
                / f"{instance_name}_global_convexity_{similarity_name}_{measure_name}.png",
                dpi=150,
            )
            plt.close(figure)
            logger.info(
                "%s / global convexity / %s / %s: Pearson r = %s",
                instance_name,
                similarity_name,
                measure_name,
                correlation_label,
            )

    return results
