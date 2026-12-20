import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from src.hybrid_evolutionary import (
    HybridEvolutionaryAlgorithm,
    RecombinationOperator,
)
from src.utils import build_distance_matrix, read_file

logger = logging.getLogger(__name__)

HYBRID_RUNS = 200
BASE_DIR = Path(__file__).resolve().parent
ALGORITHM_VARIANTS: tuple[tuple[str, RecombinationOperator, bool], ...] = (
    ("Hybrid-operator-1", "common-subpaths", True),
    ("Hybrid-operator-2-local-search", "preserve-parent-order", True),
    ("Hybrid-operator-2-no-local-search", "preserve-parent-order", False),
)


def run_experiment(time_limit: float, runs: int = HYBRID_RUNS) -> None:
    if time_limit <= 0:
        raise ValueError("The per-run time limit must be positive")
    if runs < 1:
        raise ValueError("The number of runs must be positive")

    output_dir = BASE_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_by_instance = {}

    for instance_name in ("TSPA", "TSPB"):
        points = read_file(BASE_DIR / "data" / f"{instance_name}.csv")
        distances = build_distance_matrix(points)
        costs = [point.cost for point in points]
        results_by_instance[instance_name] = {}

        for variant_name, operator, use_local_search in ALGORITHM_VARIANTS:
            logger.info(
                "Starting %s on %s (%d runs, %.4f seconds per run)",
                variant_name,
                instance_name,
                runs,
                time_limit,
            )
            solver = HybridEvolutionaryAlgorithm(
                distances,
                costs,
                time_limit=time_limit,
                recombination_operator=operator,
                use_local_search=use_local_search,
                progress_callback=lambda run_number, iterations, best_cost: logger.info(
                    "%s / %s run %d: %d generations; best objective %d",
                    instance_name,
                    variant_name,
                    run_number,
                    iterations,
                    best_cost,
                ),
            )
            result = solver.get_statistics(
                runs,
                progress_callback=lambda completed, total: logger.info(
                    "%s / %s runs: %d/%d",
                    instance_name,
                    variant_name,
                    completed,
                    total,
                ),
            )
            results_by_instance[instance_name][variant_name] = asdict(result)
            logger.info(
                "%s / %s: objective average %.1f (best %d, worst %d); "
                "runtime average %.4f s",
                instance_name,
                variant_name,
                result.average,
                result.min,
                result.max,
                result.average_time,
            )

    results_path = output_dir / "hybrid_results.json"
    with results_path.open("w", encoding="utf-8") as results_file:
        json.dump(
            {
                "runs": runs,
                "time_limit_seconds": time_limit,
                "population_size": 20,
                "results": results_by_instance,
            },
            results_file,
            indent=2,
        )
        results_file.write("\n")
    logger.info("Hybrid results saved to %s", results_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the hybrid evolutionary algorithm on TSPA and TSPB."
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        required=True,
        help="Per-run time budget in seconds (match the ILS/LNS experiment budget).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=HYBRID_RUNS,
        help=f"Runs per algorithm variant and instance (default: {HYBRID_RUNS}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    arguments = _parse_args()
    run_experiment(arguments.time_limit, arguments.runs)
