import argparse
import json
import logging
import random
from dataclasses import asdict
from pathlib import Path

from src.hybrid_evolutionary import (
    HybridEvolutionaryAlgorithm,
    RecombinationOperator,
)
from src.utils import build_distance_matrix, build_report, read_file
from src.visualization import plot_solution

logger = logging.getLogger(__name__)

HYBRID_RUNS = 20
BASE_DIR = Path(__file__).resolve().parent
ALGORITHM_VARIANTS: tuple[
    tuple[
        str,
        RecombinationOperator,
        bool,
        float,
        bool,
        bool,
        bool,
    ],
    ...,
] = (
    ("Hybrid-operator-1", "common-subpaths", True, 0.0, False, False, False),
    (
        "Hybrid-operator-2-local-search",
        "preserve-parent-order",
        True,
        0.0,
        False,
        False,
        False,
    ),
    (
        "Hybrid-operator-2-no-local-search",
        "preserve-parent-order",
        False,
        0.0,
        False,
        False,
        False,
    ),
    ("Control-baseline", "common-subpaths", True, 0.0, False, False, False),
    ("Guided-nodes-only", "common-subpaths", True, 0.0, False, True, False),
    ("Guided-joins-only", "common-subpaths", True, 0.0, False, False, True),
    ("Diversity-only", "common-subpaths", True, 0.20, True, False, False),
    ("Guided-nodes-joins", "common-subpaths", True, 0.0, False, True, True),
    ("Ideas-1-3", "common-subpaths", True, 0.20, True, True, True),
    ("Own-method-ideas-1-3", "common-subpaths", True, 0.20, True, True, True),
)


def run_experiment(
    time_limit: float,
    runs: int = HYBRID_RUNS,
    selected_variants: set[str] | None = None,
    output_name: str = "hybrid_results.json",
    seed: int | None = None,
) -> None:
    if time_limit <= 0:
        raise ValueError("The per-run time limit must be positive")
    if runs < 1:
        raise ValueError("The number of runs must be positive")

    output_dir = BASE_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_by_instance = {}
    points_by_instance = {}

    for instance_name in ("TSPA", "TSPB"):
        points = read_file(BASE_DIR / "data" / f"{instance_name}.csv")
        points_by_instance[instance_name] = points
        distances = build_distance_matrix(points)
        costs = [point.cost for point in points]
        results_by_instance[instance_name] = {}

        variants = (
            variant
            for variant in ALGORITHM_VARIANTS
            if selected_variants is None or variant[0] in selected_variants
        )
        for (
            variant_name,
            operator,
            use_local_search,
            diversity_threshold,
            use_diversity,
            use_guided_nodes,
            use_guided_joins,
        ) in variants:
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
                diversity_threshold=diversity_threshold,
                use_diversity=use_diversity,
                use_guided_nodes=use_guided_nodes,
                use_guided_joins=use_guided_joins,
                rng=random.Random(seed),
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

        for variant_name, result in results_by_instance[instance_name].items():
            title = f"{instance_name} - {variant_name} " f"(cost {result['min']})"
            underscore_path = output_dir / f"{instance_name}_{variant_name}.png"
            cycle_path = output_dir / f"{instance_name}-{variant_name}-cycle.png"
            plot_solution(
                points_by_instance[instance_name],
                result["best_cycle"],
                title=title,
                save_path=str(underscore_path),
                show=False,
            )
            plot_solution(
                points_by_instance[instance_name],
                result["best_cycle"],
                title=title,
                save_path=str(cycle_path),
                show=False,
            )
            logger.info(
                "%s / %s cycle plots saved to %s and %s",
                instance_name,
                variant_name,
                underscore_path,
                cycle_path,
            )

    results_path = output_dir / output_name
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
    report_path = output_dir / "hybrid_report.md"
    report_path.write_text(
        build_report(results_by_instance),
        encoding="utf-8",
    )
    logger.info("Hybrid report saved to %s", report_path)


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
    parser.add_argument(
        "--variant",
        action="append",
        choices=[variant[0] for variant in ALGORITHM_VARIANTS],
        help="Run only this named variant. Repeat for multiple variants.",
    )
    parser.add_argument(
        "--output",
        default="hybrid_results.json",
        help="Output JSON filename inside results/.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for reproducible experiments.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    arguments = _parse_args()
    run_experiment(
        arguments.time_limit,
        arguments.runs,
        set(arguments.variant) if arguments.variant else None,
        arguments.output,
        arguments.seed,
    )
