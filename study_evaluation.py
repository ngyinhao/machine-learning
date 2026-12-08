from itertools import product
from random import Random

from fleet import FLEET_CASES, FleetRun
from fulfillment import CASES as SHIFT_CASES, CHECKPOINT_RELEASE_OFFSETS, SHIFT_TICKS, FulfillmentRun, shift_passed
from warehouse import ENERGY_SCALE, HELD_OUT_LAYOUT, HORIZON, ORIGINAL_LAYOUT, PICK_BAYS, SCRIPT_RELEASE_TICKS, TrainingRun


PHASES = dict(zip(
    (f"v{index}" for index in range(8)),
    (*TrainingRun.environments, FleetRun.environment, FulfillmentRun.environment),
))
STUDY_PANELS = ("development", "initial", "replication", "charging-development", "charging-validation",
                "shift-development")


def evaluation_panel(phase, split, replication=False):
    held_out = split == "confirmation"
    if phase == "v7":
        offset = (1 if replication else -3) if held_out else 0
        return [{"shift": case, "release_offset_after_tick_zero": offset} for case in SHIFT_CASES]
    if phase == "v6":
        return [{"fleet": case} for case in FLEET_CASES if (case[1] != case[2]) == held_out]
    shifted_starts = ((1, 6), (3, 5)) if replication else ((1, 4), (2, 5))
    starts = shifted_starts if held_out and phase in ("v0", "v1") else (None,)
    orders = (None,) if phase == "v0" else tuple(PICK_BAYS)
    batteries = (None,) if phase in ("v0", "v1") else ("full", "low")
    layout = HELD_OUT_LAYOUT if phase == "v4" and held_out else ORIGINAL_LAYOUT
    release = SCRIPT_RELEASE_TICKS[int(held_out)] if phase == "v5" else None
    override = {"full": 47, "low": 14} if replication else {"full": 48, "low": 13}
    return [
        {"start": start, "order": order, "battery_case": battery, "layout": layout, "release_tick": release,
         "charge_override": override[battery] if held_out and (phase in ("v2", "v3") or replication and battery) else None}
        for start, order, battery in product(starts, orders, batteries)
    ]


def frozen_result(phase, run, case, seed):
    if phase == "v7":
        result, frames = run.frozen_shift(tuple(case["shift"]), case["release_offset_after_tick_zero"], seed, trace=True)
        return {**result, "orders": frames[-1]["shift"]["orders"]}
    source = Random(seed)
    if phase == "v6":
        result, frames = run._episode(tuple(case["fleet"]), learn=False, trace=True, random_source=source)
        return {**result, "depletions": sum(robot["outcome"] == "depleted" for robot in frames[-1]["fleet"])}
    world = run._warehouse(case["order"], case["battery_case"], case["layout"], case["release_tick"])
    if case["start"] is not None:
        world.position = case["start"]
    if case["charge_override"] is not None:
        world.charge = world.initial_charge = case["charge_override"] * ENERGY_SCALE
    return run._episode(world, source, 0.0, False, False, len(run.history))[0]


def score_trial(phase, result):
    completed = result["outcome"] == "delivered"
    orders = result.get("orders_completed", int(completed))
    depletions = result.get("depletions", int(result["outcome"] == "depleted"))
    blocked = result.get("blocked", 0)
    stalls = result.get("stall_ticks", 0)
    denials = result.get("primary_denials", result.get("first_denials", 0)) + result.get(
        "scripted_denials", result.get("second_denials", 0)
    )
    passed = shift_passed(result) if phase == "v7" else completed and not (depletions or blocked or stalls)
    if phase == "v7":
        cost = result.get("mean_cycle_ticks") or SHIFT_TICKS
    else:
        cost = result["steps"] if completed else HORIZON + 1
    return dict(passed=int(passed), orders_completed=orders, depletions=depletions, blocked=blocked,
                stalls=stalls, denials=denials, cost_ticks=cost, energy=result["energy"])


def evaluate_study_policy(environment, run, training_seed, panel):
    if panel not in STUDY_PANELS:
        raise ValueError("Choose a study evaluation panel.")
    phase = next(phase for phase, name in PHASES.items() if name == environment)
    if panel in ("charging-development", "charging-validation"):
        if phase != "v2":
            raise ValueError("The additional charging validation cases are available in V2.")
        charges = {"full": (43, 48), "low": (13, 18)} if panel == "charging-development" else {
            "full": (41, 49), "low": (11, 17),
        }
        scenarios = [
            {**case, "charge_override": charge}
            for case in evaluation_panel(phase, "development")
            for charge in charges[case["battery_case"]]
        ]
    elif panel == "shift-development":
        if phase != "v7":
            raise ValueError("The shifted development schedules are available in V7.")
        scenarios = [{"shift": case, "release_offset_after_tick_zero": offset}
                     for offset in CHECKPOINT_RELEASE_OFFSETS for case in SHIFT_CASES]
    else:
        split = "development" if panel == "development" else "confirmation"
        scenarios = evaluation_panel(phase, split, panel == "replication")
    trials = []
    for index, scenario in enumerate(scenarios):
        case_index = index % len(SHIFT_CASES) if panel == "shift-development" else index
        evaluation_seed = 8201 + case_index + training_seed * 101
        result = frozen_result(phase, run, scenario, evaluation_seed)
        trials.append(dict(case=index, evaluation_seed=evaluation_seed, scenario=scenario,
                           result=result, **score_trial(phase, result)))
    evaluation = {"phase": phase, "panel": panel, "training_seed": training_seed,
                  "trials": trials, "passes": sum(trial["passed"] for trial in trials)}
    if phase == "v7" and run.selected_episode is not None:
        evaluation["checkpoint_episode"] = run.selected_episode
    return evaluation
