import logging
from pathlib import Path

from src.global_convexity import generate_local_optima, plot_global_convexity
from src.multi_start_search import IteratedLocalSearch, MultipleStartLocalSearch
from src.utils import build_distance_matrix, read_file

logger = logging.getLogger(__name__)

MULTI_START_RUNS = 2
MULTI_START_ITERATIONS = 400
GLOBAL_CONVEXITY_RUNS = 1000
BASE_DIR = Path(__file__).resolve().parent


def run_experiment() -> None:
    output_dir = BASE_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    for instance_name in ("TSPA", "TSPB"):
        logger.info("Starting global convexity test for %s", instance_name)
        points = read_file(BASE_DIR / "data" / f"{instance_name}.csv")
        distances = build_distance_matrix(points)
        costs = [point.cost for point in points]

        msls = MultipleStartLocalSearch(
            distances,
            costs,
            iterations=MULTI_START_ITERATIONS,
            progress_callback=lambda run_number, completed, total, best_cost: logger.info(
                "%s / MSLS run %d/%d: %d/%d starts; current best objective %d",
                instance_name,
                run_number,
                MULTI_START_RUNS,
                completed,
                total,
                best_cost,
            ),
        )
        msls_result = msls.get_statistics(
            MULTI_START_RUNS,
            progress_callback=lambda completed, total: logger.info(
                "%s / MSLS timing runs: %d/%d", instance_name, completed, total
            ),
        )
        logger.info(
            "%s / MSLS average runtime: %.4f s",
            instance_name,
            msls_result.average_time,
        )

        ils = IteratedLocalSearch(
            distances,
            costs,
            time_limit=msls_result.average_time,
            progress_callback=lambda run_number, completed, best_cost: logger.info(
                "%s / ILS run %d/%d: %d local searches; current best objective %d",
                instance_name,
                run_number,
                MULTI_START_RUNS,
                completed,
                best_cost,
            ),
        )
        ils_result = ils.get_statistics(
            MULTI_START_RUNS,
            progress_callback=lambda completed, total: logger.info(
                "%s / ILS runs: %d/%d", instance_name, completed, total
            ),
        )
        logger.info(
            "%s / ILS best objective: %d",
            instance_name,
            ils_result.min,
        )

        cycles, objectives = generate_local_optima(
            distances,
            costs,
            count=GLOBAL_CONVEXITY_RUNS,
            progress_callback=lambda completed, total: logger.info(
                "%s / greedy local optima: %d/%d",
                instance_name,
                completed,
                total,
            ),
        )
        plot_global_convexity(
            instance_name,
            cycles,
            objectives,
            ils_result.best_cycle,
            output_dir,
        )

    logger.info("Global convexity charts saved to %s", output_dir)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_experiment()
