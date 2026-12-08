"""Search for a reliable warehouse configuration under phase-specific operational checks."""

import argparse
import csv
import json
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from run_bmds2114_experiments import (
    ALGORITHMS, EPISODE_FIELDS, PHASES, ROOT, SOURCE_FILES, Configuration, create_run, default_hyperparameters,
    digest, episode_metrics, git, json_text, policy_snapshot, run_type, tuning_candidates, utc_now,
)
from fleet import FLEET_CASES, FleetWarehouse
from fulfillment import CASES as SHIFT_CASES, RELEASES, SHIFT_TICKS, FulfillmentWarehouse
from warehouse import (
    BATTERY_CAPACITY, DOCK, ENERGY_SCALE, FLOOR_ACTIONS, HELD_OUT_LAYOUT, MOVE_ENERGY, ORIGINAL_LAYOUT,
    PICK_BAYS, SCRIPT_RELEASE_TICKS, START, TRAINING_LAYOUTS, WAIT, create_warehouse, distances_to,
    move_target, resolve_aisle_moves,
)


BASE_BUDGET = dict(zip(PHASES, (160, 240, 230, 250, 300, 320, 160, 96)))
DEVELOPMENT = (4103, 4127, 4153)
CONFIRMATION = (5303, 5309, 5323, 5333, 5347, 5351, 5381, 5387)
VISITED_SHIFTS = {
    **RELEASES, "early_wave": (0, 0, 5, 5, 17, 17, 31, 31, 48, 48, 63, 63),
    "steady": (0, 0, 18, 35, 51, 67),
}
RESERVED_SHIFTS = {
    "variable_pace": (0, 0, 23, 39, 54, 70),
    "uneven_burst": (0, 0, 7, 7, 15, 23, 23, 34, 40, 40, 56, 68),
}
IDENTITY_FIELDS = ("phase", "fit_id", "training_id", "variant_id", "algorithm", "split", "seed")
TRIAL_FIELDS = (*IDENTITY_FIELDS, "case", "case_json", "evaluation_seed", "passed", "checked_orders",
                *EPISODE_FIELDS, "orders_json", "changed_actions", "joint_choice_ticks", "evaluation_seconds")
RUN_FIELDS = (*IDENTITY_FIELDS, "stage", "timestamp_utc", "episodes", "steps", "seconds", "policy_sha256",
              "variant_json")
SUMMARY_FIELDS = ("phase", "stage", "role", "algorithm", "variant", "variant_id", "settings_json",
                  "trial_count", "passes", "pass_rate", "mean_orders", "mean_ticks", "mean_energy",
                  "mean_denials", "mean_cycle_ticks", "battery_incidents", "seed_pass_sd", "fit_ids_json",
                  "selected")


@dataclass(frozen=True)
class Variant:
    name: str
    configuration: Configuration
    episodes: int
    curriculum: bool = False
    guidance: float = 0
    coordinated: bool = False
    reserve: int = 0

    @property
    def identifier(self):
        spec = asdict(self)
        del spec["name"]
        return digest(spec)[:16]


def cases_for(phase, split):
    held = split == "confirmation"
    if phase == "v7":
        schedules = RESERVED_SHIFTS if held else VISITED_SHIFTS
        return tuple(dict(workload=workload, releases=releases, item=item)
                     for (workload, releases), item in product(schedules.items(), PICK_BAYS))
    if phase == "v6":
        charges = ((15, 50), (50, 18), (11, 27), (26, 13)) if held else (
            (50, 50), (12, 50), (50, 12), (12, 12),
        )
        return tuple(dict(item=item, charge=first, second_charge=second)
                     for item, (first, second) in product(PICK_BAYS, charges))
    orders = (None,) if phase == "v0" else tuple(PICK_BAYS)
    if phase in ("v0", "v1"):
        starts = ((1, 7), (5, 5), (8, 6)) if held else (START, (1, 4), (2, 5), (1, 3), (2, 2), (8, 4))
        return tuple(dict(item=item, start=start, layout=ORIGINAL_LAYOUT) for item, start in product(orders, starts))
    charges = (11, 19, 36) if held else (12, 18, 50)
    layouts = (HELD_OUT_LAYOUT,) if held and phase == "v4" else (
        TRAINING_LAYOUTS if phase == "v4" else (ORIGINAL_LAYOUT,)
    )
    releases = (6, 11) if held and phase == "v5" else SCRIPT_RELEASE_TICKS if phase == "v5" else (None,)
    return tuple(dict(item=item, charge=charge, layout=layout, release=release)
                 for item, charge, layout, release in product(orders, charges, layouts, releases))


def single_world(phase, case):
    release = case.get("release")
    world = create_warehouse(
        False, case["item"], "full" if "charge" in case else None,
        packing=phase in ("v3", "v4", "v5"), layout=case["layout"],
        release_tick=SCRIPT_RELEASE_TICKS[0] if release is not None else None,
    )
    if release is not None:
        world.release_tick = release
    if "charge" in case:
        world.initial_charge = world.charge = case["charge"] * ENERGY_SCALE
        world.battery_case = f'{case["charge"]}_units'
    if "start" in case:
        world.position = case["start"]
    return world


class StudyFulfillment(FulfillmentWarehouse):
    def __init__(self, workload, first_item, *, reserve, releases=None):
        super().__init__(workload if workload in RELEASES else "paced", first_item)
        self.study_reserve = reserve
        self.workload = workload
        if releases is not None:
            other = next(item for item in PICK_BAYS if item != first_item)
            self.schedule = tuple((tick, (first_item, other)[index % 2]) for index, tick in enumerate(releases))

    def _trip_charge(self, index, order):
        return min(BATTERY_CAPACITY, super()._trip_charge(index, order) + self.study_reserve * ENERGY_SCALE)


def fit_run(phase, variant, seed):
    run = create_run(phase, variant.configuration, seed, variant.episodes)
    if phase == "v7":
        run.cases = SHIFT_CASES
        run.warehouse_type = partial(StudyFulfillment, reserve=variant.reserve)
    if phase == "v6" and variant.curriculum:
        run.cases = FLEET_CASES
    if phase not in ("v6", "v7") and variant.curriculum:
        scenario_random = Random(seed ^ 0x8A21)
        cases = cases_for(phase, "development")
        if phase in ("v0", "v1"):
            reserved_starts = {case["start"] for case in cases_for(phase, "confirmation")}
            starts = tuple(cell for cell in FLOOR_ACTIONS[ORIGINAL_LAYOUT] if cell not in reserved_starts | {DOCK})
            cases = tuple({**case, "start": start} for case in cases if case["start"] == START for start in starts)
        run._warehouse = lambda *unused: single_world(phase, scenario_random.choice(cases))
    run.advance(run.total)
    return run


def native_scores(agent, state):
    if hasattr(agent, "network"):
        return agent.values(agent.network, state)
    return agent.values.get(agent.key(state)) or agent.initial_values(state)


def single_trial(phase, run, variant, case, seed):
    world = single_world(phase, case)
    source = Random(seed)
    changed = choices = 0
    if not variant.guidance:
        result, _ = run._episode(world, source, 0.0, False, False, len(run.history))
        return result, changed, choices

    agent = run.agent
    native_select = agent.select

    def guided_select(state, epsilon, random_source, learn):
        nonlocal changed, choices
        action = native_select(state, epsilon, random_source, learn)
        if phase == "v0":
            moves = FLOOR_ACTIONS[world.layout][world.position]
            distance = distances_to(world.layout, DOCK)
            guide = min(moves, key=lambda move: distance[move_target(world.position, move)])
        else:
            moves, guide = state.actions, state.guide
        if guide is None:
            return action
        scores = native_scores(agent, state)
        preferred = max(moves, key=lambda option: scores[option] + variant.guidance * (option == guide))
        changed += preferred != action
        choices += len(moves) > 1
        return preferred

    agent.select = guided_select
    try:
        result, _ = run._episode(world, source, 0.0, False, False, len(run.history))
    finally:
        del agent.select
    return result, changed, choices


def fleet_world(phase, variant, case):
    if phase == "v7":
        return StudyFulfillment(case["workload"], case["item"], reserve=variant.reserve, releases=case["releases"])
    world = FleetWarehouse(case["item"], "full", "full")
    for robot, charge in zip(world.robots, (case["charge"], case["second_charge"])):
        robot.initial_charge = robot.charge = charge * ENERGY_SCALE
        robot.battery_case = f"{charge}_units"
    return world


def joint_move(world, observations, run, *, for_shift):
    positions = tuple(robot.position for robot in world.robots)
    if for_shift:
        priority = next((index for index, robot in enumerate(world.robots)
                         if (order := world.order_for(robot)) and order.pack_tick is not None
                         and order.delivery_tick is None), 1)
    else:
        priority = int(observations[1].remaining_steps > observations[0].remaining_steps)
    native = []
    for index, observation in enumerate(observations):
        scores = dict.fromkeys(observation.actions, 0.0)
        if observation.action_features and run.policy:
            scores = dict(zip(observation.actions, run.policy.probabilities(run.policy.actors[index], observation)))
        elif observation.action_features:
            values = native_scores(run.agents[index], observation)
            scores = {action: values[action] for action in observation.actions}
        native.append(scores)
    choices = []
    for indices in product(*(range(len(item.actions)) for item in observations)):
        actions = tuple(item.actions[index] for item, index in zip(observations, indices))
        if for_shift or all(robot.outcome == "running" for robot in world.robots):
            targets = tuple(move_target(robot.position, action) if robot.charge >= MOVE_ENERGY else robot.position
                            for robot, action in zip(world.robots, actions))
            if resolve_aisle_moves(*positions, *targets).conflict:
                continue
        progress = tuple(item.action_features[index][0] if item.action_features else 0
                         for item, index in zip(observations, indices))
        key = sum(progress), progress[priority], -actions.count(WAIT)
        policy_score = sum(scores[action] for scores, action in zip(native, actions))
        choices.append((key, policy_score, actions))
    best_key = max(choices)[0]
    eligible = [row for row in choices if row[0] == best_key]
    return max(eligible)[2], len(eligible) > 1


def fleet_trial(phase, run, variant, case, seed):
    world = fleet_world(phase, variant, case)
    totals = Counter()
    source = Random(seed)
    changed = joint_choices = energy = 0
    while world.outcome == "running":
        observations = world.observe()
        if run.policy:
            native_actions, _ = run.policy.select(observations, None)
        else:
            native_actions = run._select_actions(observations, 0.0, source, False)
        actions = native_actions
        if variant.coordinated:
            actions, meaningful_choice = joint_move(world, observations, run, for_shift=phase == "v7")
            changed += actions != native_actions
            joint_choices += meaningful_choice
        events = world.step(actions, observations) if phase == "v7" else world.step(actions)
        energy += run.energy_spent(events)
        for name, value in run.rewards(events, world.outcome, variant.configuration.reward).items():
            totals[name] += value
    result = {**world.summary(), "energy": round(energy, 2), "reward": round(sum(totals.values()), 3),
              "breakdown": dict(totals)}
    if phase == "v7":
        result["orders_json"] = json_text([asdict(order) for order in world.orders])
    return result, changed, joint_choices


def evaluation(phase, run, variant, case, seed):
    start = perf_counter()
    if phase in ("v6", "v7"):
        result, changed, choices = fleet_trial(phase, run, variant, case, seed)
    else:
        result, changed, choices = single_trial(phase, run, variant, case, seed)
    metrics = episode_metrics(phase, result)
    if phase == "v7":
        passed = metrics["orders_completed"] >= 4 and not metrics["depletions"] and not metrics["stall_ticks"]
    else:
        passed = metrics["completed"] == 1 and not metrics.get("depletions") and not metrics.get("stall_ticks")
        passed = passed and not metrics["blocked"]
    return {
        **metrics, "orders_json": result.get("orders_json"), "passed": int(passed),
        "checked_orders": metrics.get("orders_completed", metrics.get("completed", 0)),
        "changed_actions": changed, "joint_choice_ticks": choices, "evaluation_seconds": perf_counter() - start,
    }


def rank(phase, rows):
    passed = sum(row["passed"] for row in rows)
    orders = sum(row["checked_orders"] for row in rows)
    if phase == "v7":
        time = sum(row.get("mean_cycle_ticks") or SHIFT_TICKS for row in rows)
    else:
        time = sum(row["completion_cost_ticks"] for row in rows)
    return (passed, orders, -sum(row.get("depletions", 0) for row in rows), -time,
            -sum(row["energy"] for row in rows), -sum(row.get("traffic_denials", 0) for row in rows))


class Study:
    def __init__(self, phase, label, output, quick):
        self.phase = phase
        self.label = label
        self.output = output
        self.seeds = {"development": DEVELOPMENT[:1] if quick else DEVELOPMENT,
                      "confirmation": CONFIRMATION[:1] if quick else CONFIRMATION}
        self.budget = min(12, BASE_BUDGET[phase]) if quick else BASE_BUDGET[phase]
        self.records = {}
        self.fits = {}
        self.writers = {}
        self.streams = {}

    def collect(self):
        schemas = {
            "runs": RUN_FIELDS, "trials": TRIAL_FIELDS,
            "training": (*IDENTITY_FIELDS, "episode", *EPISODE_FIELDS), "summary": SUMMARY_FIELDS,
        }
        with ExitStack() as stack:
            for name, schema in schemas.items():
                path = self.output / f"{self.label}-{self.phase}-{name}.csv"
                self.streams[name] = stack.enter_context(path.open("x", encoding="utf-8", newline=""))
                self.writers[name] = csv.DictWriter(self.streams[name], schema)
                self.writers[name].writeheader()
            return self.search()

    def test(self, variant, split, stage):
        key = (variant.identifier, split)
        if key in self.records:
            return self.records[key]
        all_trials = []
        for seed in self.seeds[split]:
            algorithm = variant.configuration.algorithm
            fit_id = f"{self.label}-{self.phase}-{split}-{variant.identifier}-{seed}"
            fit_key = (variant.configuration.identifier, variant.episodes, variant.curriculum, variant.reserve, seed)
            identity = dict(phase=self.phase, fit_id=fit_id, training_id=digest(fit_key)[:16],
                            variant_id=variant.identifier, algorithm=algorithm, split=split, seed=seed)
            fit = self.fits.get(fit_key)
            if fit is None:
                start = perf_counter()
                run = fit_run(self.phase, variant, seed)
                elapsed = perf_counter() - start
                self.fits[fit_key] = (run, elapsed)
            else:
                run, elapsed = fit
            agents = (run.agent,) if self.phase not in ("v6", "v7") else ((run.policy,) if run.policy else run.agents)
            fingerprint = digest([policy_snapshot(agent) for agent in agents])
            for episode in run.history:
                self.writers["training"].writerow({**identity, "episode": episode["episode"],
                                                  **episode_metrics(self.phase, episode)})
            for index, case in enumerate(cases_for(self.phase, split), 1):
                evaluation_seed = (16000 if split == "confirmation" else 14000) + index
                raw = evaluation(self.phase, run, variant, case, evaluation_seed)
                row = {**identity, **raw, "case": index, "case_json": json_text(case), "evaluation_seed": evaluation_seed}
                self.writers["trials"].writerow(row)
                all_trials.append(row)
            self.writers["runs"].writerow({
                **identity, "stage": stage, "timestamp_utc": utc_now(), "episodes": variant.episodes,
                "steps": sum(episode["steps"] for episode in run.history), "seconds": elapsed,
                "policy_sha256": fingerprint, "variant_json": json_text(asdict(variant)),
            })
            for stream in self.streams.values():
                stream.flush()
        self.records[key] = all_trials
        return all_trials

    def summarize(self, variant, stage, role, rows, *, selected):
        def use(key):
            return [row[key] for row in rows if row.get(key) is not None]

        policy_rates = [mean(row["passed"] for row in rows if row["seed"] == seed)
                        for seed in sorted({row["seed"] for row in rows})]
        self.writers["summary"].writerow(dict(
            phase=self.phase, stage=stage, role=role, algorithm=variant.configuration.algorithm,
            variant=variant.name, variant_id=variant.identifier, settings_json=json_text(asdict(variant)),
            trial_count=len(rows), passes=sum(use("passed")), pass_rate=mean(use("passed")),
            mean_orders=mean(use("checked_orders")), mean_ticks=mean(use("steps")), mean_energy=mean(use("energy")),
            mean_denials=mean(use("traffic_denials")) if use("traffic_denials") else None,
            mean_cycle_ticks=mean(use("mean_cycle_ticks")) if use("mean_cycle_ticks") else None,
            battery_incidents=sum(use("depletions")), seed_pass_sd=stdev(policy_rates) if len(policy_rates) > 1 else None,
            fit_ids_json=json_text(sorted({row["fit_id"] for row in rows})), selected=int(selected),
        ))

    def select(self, candidates, stage):
        observations = [(variant, self.test(variant, "development", stage)) for variant in candidates]
        winner = max(observations, key=lambda item: rank(self.phase, item[1]))[0]
        for variant, rows in observations:
            self.summarize(variant, stage, "", rows, selected=variant.identifier == winner.identifier)
        return winner

    def adaptive_candidates(self, tuned):
        phase = self.phase
        if phase == "v0":
            return [
                replace(tuned[algo], name="route_start_curriculum", episodes=2 * self.budget, curriculum=True)
                for algo in ("q_learning", "sarsa")
            ] + [replace(tuned["q_learning"], name="tabular_route_preference", episodes=2 * self.budget,
                         curriculum=True, guidance=120)]
        if phase in ("v1", "v2", "v3", "v4", "v5"):
            candidate = tuned["dqn"]
            return [
                replace(tuned["q_learning"], name="route_start_curriculum", episodes=2 * self.budget, curriculum=True),
                replace(candidate, name="dqn_scenario_curriculum", curriculum=True),
                replace(candidate, name="dqn_waypoint_preference", guidance=0.5, curriculum=True),
                replace(candidate, name="dqn_stronger_waypoint_preference", guidance=4, curriculum=True),
            ]
        if phase == "v6":
            return [replace(tuned[algo], name="fleet_energy_curriculum", curriculum=True) for algo in ("q_learning", "sarsa")] + [
                replace(tuned[algo], name="learned_scores_with_joint_reservations", curriculum=True, coordinated=True)
                for algo in ("sarsa", "ppo")
            ]
        return [
            replace(tuned[algo], name="learned_scores_with_joint_reservations", coordinated=True, reserve=reserve)
            for algo, reserve in product(("sarsa", "ppo"), (2, 4))
        ]

    def search(self):
        phase = self.phase
        reward = run_type(phase).reward_weights
        defaults = {algorithm: Variant("default", Configuration(
            algorithm, reward, default_hyperparameters(phase, algorithm),
        ), self.budget) for algorithm in ALGORITHMS}
        leader = self.select(list(defaults.values()), "baseline")
        print(f"{phase}: provisional baseline {leader.configuration.algorithm}", flush=True)
        reward_candidates = [leader, *(
            replace(leader, name=name, configuration=replace(leader.configuration, reward=replace(reward, **changes)))
            for name, changes in PHASES[phase].reward_variations.items()
        )]
        selected_reward = self.select(reward_candidates, "reward_search")
        reward_only = {algorithm: replace(variant, name=selected_reward.name,
                                         configuration=replace(variant.configuration, reward=selected_reward.configuration.reward))
                       for algorithm, variant in defaults.items()}
        for variant in reward_only.values():
            self.summarize(variant, "reward_check", "", self.test(variant, "development", "reward_check"), selected=True)
        tuned = {}
        for algorithm, variant in reward_only.items():
            candidates = [variant, *(replace(variant, name=name, configuration=configuration)
                         for name, configuration in tuning_candidates(variant.configuration).items())]
            tuned[algorithm] = self.select(candidates, f"tuning_{algorithm}")
        finalists = [*tuned.values(), *self.adaptive_candidates(tuned)]
        champion = self.select(finalists, "adaptive_screen")
        probe = self.test(champion, "development", "adaptive_screen")
        if not all(row["passed"] for row in probe):
            amended = [replace(variant, name=f"{variant.name}_extended", episodes=2 * variant.episodes)
                       for variant in finalists[4:]]
            champion = self.select([champion, *amended], "extended_screen")
            finalists.extend(amended)
        print(f"{phase}: frozen finalist {champion.configuration.algorithm} / {champion.name}", flush=True)

        frozen = {
            **{f"{algorithm}:{role}": variant
               for role, group in (("default", defaults), ("reward_only", reward_only), ("tuned", tuned))
               for algorithm, variant in group.items()},
            **{f"{algorithm}:operational": max(
                (candidate for candidate in finalists if candidate.configuration.algorithm == algorithm),
                key=lambda candidate: rank(phase, self.test(candidate, "development", "adaptive_screen")),
            ) for algorithm in ALGORITHMS},
            "validation_leader": champion,
        }
        outcomes = [(role, variant, self.test(variant, "confirmation", "confirmation"))
                    for role, variant in frozen.items()]
        for role, variant, rows in outcomes:
            self.summarize(variant, "confirmation", role, rows, selected=False)
        _, winner, confirmed = max(outcomes, key=lambda item: rank(phase, item[2]))
        self.summarize(winner, "confirmation", "winner", confirmed, selected=True)
        passes = sum(row["passed"] for row in confirmed)
        print(f"{phase}: {winner.configuration.algorithm} / {winner.name} passed {passes}/{len(confirmed)} checks",
              flush=True)
        return dict(champion=asdict(winner), passed=passes, trials=len(confirmed), variants=len(self.records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=tuple(PHASES))
    parser.add_argument("--label", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve()
    output = args.output_dir or Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent / "download.csv"
    if not args.label or not all(character.isascii() and (character.isalnum() or character in "-_")
                                 for character in args.label):
        parser.error("label must contain only ASCII letters, numbers, underscores or hyphens")
    experiment = Study(args.phase, args.label, output, args.quick)
    manifest = {
        "study": args.label, "phase": args.phase, "status": "running", "quick": args.quick,
        "started_utc": utc_now(), "git_commit": git("rev-parse", "HEAD"), "python": sys.version,
        "files": {name: sha256((ROOT / name).read_bytes()).hexdigest()
                  for name in (*SOURCE_FILES, str(source.relative_to(ROOT)))},
        "command": ["python", "-B", source.relative_to(ROOT).as_posix(), *sys.argv[1:]],
        "base_episodes": experiment.budget, "seeds": experiment.seeds,
        "cases": {split: cases_for(args.phase, split) for split in experiment.seeds},
        "rank": ("Passed trials; fulfilled orders; fewer depletions; less mission/mean delivery time; "
                 "less energy; fewer traffic denials"),
        "success": ("V0–V6: requested delivery/deliveries within the horizon, no invalid movement, no depletion "
                    "and no stall ticks. V7: at least four deliveries within an 80-tick shift, no depletion and no stalls."),
    }
    path = output / f"{args.label}-{args.phase}-manifest.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    try:
        manifest["result"] = experiment.collect()
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        manifest["finished_utc"] = utc_now()
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
