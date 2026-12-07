import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean

from warehouse import AGENTS, HELD_OUT_LAYOUT, ORIGINAL_LAYOUT, TRAINING_LAYOUTS, RewardWeights, TrainingRun


ENVIRONMENTS = ("stocked_racks", "charging_dock", "pack_and_stage", "multiple_layouts", "shared_aisles")
SEEDS = (617, 719, 823)
EPISODES = 1500
SCREEN_REWARD = RewardWeights(delivery_reward=100.0, time_cost=0.2, energy_cost=0.05,
                              blocked_cost=1.0, failure_cost=100.0)


def evaluate_policy(task):
    environment, algorithm, seed = task
    multiple_layouts = environment == "multiple_layouts"
    run = TrainingRun(
        episodes=EPISODES, seed=seed, environment=environment, algorithm=algorithm,
        reward_weights=SCREEN_REWARD,
        layout_training="mixed" if multiple_layouts else "original",
    )
    run.advance(run.total)
    layouts = (*TRAINING_LAYOUTS, HELD_OUT_LAYOUT) if multiple_layouts else (ORIGINAL_LAYOUT,)
    return sum(row["steps"] for row in run.history), {layout: run.evaluate(layout) for layout in layouts}


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "environment", "algorithm", "layout", "training_ticks", "trials", "completed", "minimum_time",
        "mean_completion_ticks", "mean_energy", "mean_stall_ticks",
    ))
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as executor:
        for environment, algorithm in product(ENVIRONMENTS, AGENTS):
            runs = executor.map(evaluate_policy, ((environment, algorithm, seed) for seed in SEEDS))
            training_ticks = 0
            evaluations = {}
            for ticks, layouts in runs:
                training_ticks += ticks
                for layout, rows in layouts.items():
                    evaluations.setdefault(layout, []).extend(rows)
            for layout, rows in evaluations.items():
                completed = [row for row in rows if row["outcome"] == "delivered"]
                writer.writerow((
                    environment, algorithm, layout, training_ticks, len(rows), len(completed),
                    sum(row["steps"] == row["optimal_steps"] for row in completed),
                    round(mean(row["steps"] for row in completed), 2) if completed else "",
                    round(mean(row["energy"] for row in rows), 2),
                    round(mean(row["stall_ticks"] for row in rows), 2) if environment == "shared_aisles" else "",
                ))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
