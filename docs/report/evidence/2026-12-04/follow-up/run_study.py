from argparse import ArgumentParser
from csv import DictWriter
from dataclasses import replace
from pathlib import Path
import sys


def arguments():
    parser = ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("group", choices=("early", "layouts", "fleet", "charging", "packing", "fleet-dqn"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


args = arguments()
sys.path.insert(0, str(args.runtime.resolve()))

from agents import exploration_rate
from fleet import FleetRun
from fulfillment import FulfillmentRun, fulfillment_reference
from warehouse import (
    HELD_OUT_LAYOUT, ORIGINAL_LAYOUT, PICK_BAYS, WAIT, LayoutObservation,
    SharedWarehouse, TrainingRun, Warehouse,
)


SEEDS = (17, 42, 73)
TICK_BUDGET = 24_000


class TickBudgetReached(Exception):
    pass


class PeerHiddenWarehouse(SharedWarehouse):
    def layout_observation(self):
        base = Warehouse.layout_observation(self)
        full = super().layout_observation()
        padding = (0.0,) * (len(full.features) - len(base.features))
        return LayoutObservation(base.features + padding, base.actions, base.guide, base.remaining_steps)


class PeerHiddenRun(TrainingRun):
    def _warehouse(self, order, battery_case, layout, release_tick):
        return PeerHiddenWarehouse(order, battery_case, release_tick)


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / name).open("w", newline="", encoding="utf-8") as output:
        writer = DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)


def operational_row(row, **identifiers):
    result = {**identifiers, **{key: value for key, value in row.items() if key != "breakdown"}}
    result.update({f"reward_{key.lower()}": value for key, value in row.get("breakdown", {}).items()})
    return result


def run_for_ticks(run):
    consumed = 0
    for episode in range(1, TICK_BUDGET + 1):
        episode_start = consumed
        order = run.orders.choice(run.order_choices)
        charge = run.batteries.choice(run.battery_choices)
        layout = run.layouts.choice(run.training_layouts)
        release = run.releases.choice(run.release_choices)
        world = run._warehouse(order, charge, layout, release)
        original_step = world.step

        def budgeted_step(action):
            nonlocal consumed
            if consumed == TICK_BUDGET:
                raise TickBudgetReached
            result = original_step(action)
            consumed += 1
            return result

        world.step = budgeted_step
        epsilon = exploration_rate(episode_start + 1, TICK_BUDGET, run.epsilon_min, run.decay_fraction)
        try:
            row, _ = run._episode(world, run.random, epsilon, True, False, episode)
        except TickBudgetReached:
            return world.tick
        row.update(episode=episode, epsilon=round(epsilon, 3))
        run.history.append(row)
        if consumed == TICK_BUDGET:
            return 0
    raise RuntimeError("A training run failed to use the tick budget.")


def evaluate_single(run, phase, condition, layouts):
    rows = []
    for layout in layouts:
        for row in run.evaluate(layout):
            rows.append(operational_row(row, phase=phase, condition=condition, seed=run.seed,
                                       evaluation_floor=layout))
    return rows


def test_workflow():
    rows = []
    order = "REFILL"
    wrong_bay = Warehouse(order=order)
    wrong_bay.position = PICK_BAYS["CARTON"][1]
    wrong_bay.step(WAIT)
    rows.append(dict(case="V1 wrong bay", checks="no pickup", passed=wrong_bay.pickup_tick is None))
    empty_dock = Warehouse(order=order)
    empty_dock.position = empty_dock.floor.dock
    empty_dock.step(WAIT)
    rows.append(dict(case="V1 empty dock", checks="no delivery", passed=empty_dock.delivery_tick is None))
    unpacked = Warehouse(order=order, packing=True)
    unpacked.cargo = order
    unpacked.position = unpacked.floor.dock
    unpacked.step(WAIT)
    rows.append(dict(case="V3 unpacked at staging", checks="no delivery", passed=unpacked.delivery_tick is None))
    assert all(row["passed"] for row in rows), rows
    return rows


def early_study():
    write_csv("workflow-checks.csv", test_workflow())
    training, evaluation, charge_traces = [], [], []
    cases = (("V0", "navigation", False), ("V1", "stocked_racks", False),
             ("V2", "charging_dock", True), ("V3", "pack_and_stage", True))
    for phase, environment, warm_start in cases:
        for seed in SEEDS:
            run = TrainingRun(episodes=1500, seed=seed, algorithm="q_learning",
                              environment=environment, warm_start=warm_start)
            run.advance(run.total)
            training.extend(operational_row(row, phase=phase, condition="release_default", seed=seed,
                                            pretraining_episodes=run.pretraining_episodes,
                                            pretraining_ticks=run.pretraining_ticks) for row in run.history)
            evaluation.extend(evaluate_single(run, phase, "release_default", (ORIGINAL_LAYOUT,)))
            if warm_start:
                chosen = dict(order="REFILL", battery_case="low")
                policy = run.replay(**chosen)["frames"]
                reference = run.reference(**chosen)
                for role, trace in (("policy", policy), ("reference", reference)):
                    for step in trace:
                        charge_traces.append({key: step.get(key) for key in
                                              ("tick", "action", "outcome", "charge", "charge_capacity",
                                               "charged", "charge_ticks", "pickup_tick", "pack_tick", "delivery_tick")}
                                             | dict(phase=phase, seed=seed, role=role))
    write_csv("early-training.csv", training)
    write_csv("early-evaluation.csv", evaluation)
    write_csv("charging-traces.csv", charge_traces)


def layout_study():
    train_rows, eval_rows, run_rows = [], [], []
    conditions = (
        ("V4", "q_original", TrainingRun, "multiple_layouts", "q_learning", "original"),
        ("V4", "dqn_original", TrainingRun, "multiple_layouts", "dqn", "original"),
        ("V4", "dqn_mixed", TrainingRun, "multiple_layouts", "dqn", "mixed"),
        ("V5", "peer_visible", TrainingRun, "shared_aisles", "dqn", "original"),
        ("V5", "peer_hidden", PeerHiddenRun, "shared_aisles", "dqn", "original"),
    )
    for phase, condition, kind, environment, algorithm, layout in conditions:
        for seed in SEEDS:
            run = kind(episodes=TICK_BUDGET, seed=seed, algorithm=algorithm,
                       environment=environment, layout_training=layout)
            partial_ticks = run_for_ticks(run)
            completed_ticks = sum(row["steps"] for row in run.history)
            assert completed_ticks + partial_ticks == TICK_BUDGET
            metadata = dict(phase=phase, condition=condition, seed=seed, algorithm=algorithm)
            run_rows.append(dict(**metadata, finished_episodes=len(run.history), finished_ticks=completed_ticks,
                                 partial_ticks=partial_ticks, total_ticks=TICK_BUDGET))
            train_rows.extend(operational_row(row, **metadata) for row in run.history)
            eval_layouts = (ORIGINAL_LAYOUT, HELD_OUT_LAYOUT) if phase == "V4" else (ORIGINAL_LAYOUT,)
            eval_rows.extend(evaluate_single(run, phase, condition, eval_layouts))
    write_csv("layout-traffic-runs.csv", run_rows)
    write_csv("layout-traffic-training.csv", train_rows)
    write_csv("layout-traffic-evaluation.csv", eval_rows)


def fleet_study():
    train_rows, fleet_rows, shift_rows = [], [], []
    for phase, kind in (("V6", FleetRun), ("V7", FulfillmentRun)):
        for seed in SEEDS:
            run = kind(episodes=1500, seed=seed, algorithm="ppo", environment=kind.environment)
            run.advance(run.total)
            train_rows.extend(operational_row(row, phase=phase, seed=seed) for row in run.history)
            for case_id, case in enumerate(run.cases, 1):
                if phase == "V6":
                    for mode, sample in (("sampled", 0), ("greedy", None)):
                        replay = run.replay(case, trace=False, sample=sample)["result"]
                        fleet_rows.append(operational_row(replay, seed=seed, case_id=case_id, mode=mode))
                else:
                    reference = fulfillment_reference(case)[-1]["shift"]
                    for sample in range(4):
                        replay = run.replay(case, trace=False, sample=sample)["result"]
                        shift_rows.append(operational_row(
                            replay, seed=seed, case_id=case_id, sample=sample,
                            dispatch_throughput=reference["throughput"],
                            dispatch_backlog=reference["backlog"],
                            dispatch_queue_wait_ticks=reference["queue_wait_ticks"],
                        ))
    write_csv("fleet-training.csv", train_rows)
    write_csv("v6-matched-replay.csv", fleet_rows)
    write_csv("v7-matched-dispatch.csv", shift_rows)


def charging_study():
    train_rows, eval_rows, run_rows = [], [], []

    def test(condition, seeds, stage, time_cost, gamma, sarsa=False):
        results = []
        for seed in seeds:
            run = TrainingRun(episodes=1500, seed=seed, algorithm="q_learning",
                              environment="charging_dock", warm_start=True)
            run.reward_weights = replace(run.reward_weights, time_cost=time_cost)
            run.agent.gamma = gamma
            run.agent.on_policy = sarsa
            partial_ticks = run_for_ticks(run)
            finished_ticks = sum(row["steps"] for row in run.history)
            assert finished_ticks + partial_ticks == TICK_BUDGET
            metadata = dict(stage=stage, condition=condition, seed=seed, time_cost=time_cost, gamma=gamma,
                            update="sarsa" if sarsa else "q_learning", pretraining_episodes=run.pretraining_episodes,
                            pretraining_ticks=run.pretraining_ticks)
            run_rows.append(dict(**metadata, finished_ticks=finished_ticks, partial_ticks=partial_ticks,
                                 total_target_ticks=TICK_BUDGET, finished_episodes=len(run.history)))
            train_rows.extend(operational_row(row, **metadata) for row in run.history)
            results.extend(operational_row(row, **metadata) for row in run.evaluate())
        eval_rows.extend(results)
        return results

    def improvement(candidate, baseline):
        def count(rows, predicate):
            return sum(row["outcome"] == "delivered" and predicate(row) for row in rows)

        def low_refill(row):
            return row["order"] == "REFILL" and row["battery_case"] == "low"

        def full_charge(row):
            return row["battery_case"] == "full"

        return (count(candidate, low_refill) > count(baseline, low_refill)
                and count(candidate, full_charge) >= count(baseline, full_charge)
                and count(candidate, bool) > count(baseline, bool))

    baseline = test("default", SEEDS, "development", 0.20, 0.85)
    reward = test("lower_time_cost", SEEDS, "development", 0.05, 0.85)
    time_cost = 0.20
    incumbent = baseline
    choice = "default"
    use_sarsa = False
    if improvement(reward, baseline):
        time_cost = 0.05
        incumbent = reward
        choice = "lower_time_cost"
        alternative = test("sarsa_lower_time_cost", SEEDS, "development", time_cost, 0.85, sarsa=True)
        if improvement(alternative, incumbent):
            incumbent = alternative
            choice = "sarsa_lower_time_cost"
            use_sarsa = True
    tuned = test("higher_gamma", SEEDS, "development", time_cost, 0.95, sarsa=use_sarsa)
    gamma = 0.85
    if improvement(tuned, incumbent):
        choice = "higher_gamma"
        gamma = 0.95

    confirmation_seeds = (101, 137, 181)
    test("default", confirmation_seeds, "confirmation", 0.20, 0.85)
    if choice != "default":
        test(choice, confirmation_seeds, "confirmation", time_cost, gamma, sarsa=use_sarsa)
    write_csv("charging-refinement-runs.csv", run_rows)
    write_csv("charging-refinement-training.csv", train_rows)
    write_csv("charging-refinement-evaluation.csv", eval_rows)


def fleet_dqn_study():
    training, evaluation = [], []
    for seed in SEEDS:
        run = FleetRun(episodes=1500, seed=seed, algorithm="dqn", environment=FleetRun.environment)
        run.advance(run.total)
        training.extend(operational_row(row, seed=seed) for row in run.history)
        for case_id, case in enumerate(run.cases, 1):
            replay = run.replay(case, trace=False)["result"]
            evaluation.append(operational_row(replay, seed=seed, case_id=case_id, mode="greedy"))
    write_csv("v6-dqn-training.csv", training)
    write_csv("v6-dqn-evaluation.csv", evaluation)


def packing_study():
    training, evaluation, budgets = [], [], []
    for seed in SEEDS:
        run = TrainingRun(episodes=1500, seed=seed, algorithm="q_learning",
                          environment="pack_and_stage", warm_start=True)
        partial_ticks = run_for_ticks(run)
        finished_ticks = sum(row["steps"] for row in run.history)
        assert finished_ticks + partial_ticks == TICK_BUDGET
        budgets.append(dict(seed=seed, pretraining_episodes=run.pretraining_episodes,
                            pretraining_ticks=run.pretraining_ticks, finished_episodes=len(run.history),
                            finished_ticks=finished_ticks, partial_ticks=partial_ticks,
                            total_target_ticks=TICK_BUDGET))
        training.extend(operational_row(row, seed=seed) for row in run.history)
        evaluation.extend(evaluate_single(run, "V3", "fixed_ticks", (ORIGINAL_LAYOUT,)))
    write_csv("packing-fixed-tick-runs.csv", budgets)
    write_csv("packing-fixed-tick-training.csv", training)
    write_csv("packing-fixed-tick-evaluation.csv", evaluation)


if __name__ == "__main__":
    args.output.mkdir(parents=True, exist_ok=True)
    {
        "early": early_study,
        "layouts": layout_study,
        "fleet": fleet_study,
        "charging": charging_study,
        "packing": packing_study,
        "fleet-dqn": fleet_dqn_study,
    }[args.group]()
