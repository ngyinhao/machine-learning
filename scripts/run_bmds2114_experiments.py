"""Collect BMDS2114 warehouse experiment evidence with the local simulator."""

import argparse
import csv
import json
import platform
import re
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import FleetPPOSettings, PPOSettings, policy_snapshot
from fleet import FLEET_Q_LEARNING_DEFAULTS, FLEET_STANDARD_CASES, FleetRun
from fulfillment import CASES as SHIFT_CASES, RELEASES, SHIFT_TICKS, FulfillmentRun
from warehouse import (
    EXPLORATION_DEFAULTS, GAMMA, HELD_OUT_LAYOUT, HORIZON, ORIGINAL_LAYOUT, PICK_BAYS,
    SCRIPT_RELEASE_TICKS, SUCCESS_OUTCOMES, TABULAR_DEFAULTS, TRAINING_LAYOUTS,
    RewardWeights, TrainingRun,
)


ALGORITHMS = ("q_learning", "sarsa", "dqn", "ppo")
DEVELOPMENT_SEEDS = (1201, 1213, 1231, 1237, 1249, 1259, 1277, 1283)
CONFIRMATION_SEEDS = (2203, 2207, 2213, 2221, 2237, 2239, 2243, 2251)
SIGNIFICANCE = 0.05
SOURCE_FILES = ("agents.py", "warehouse.py", "fleet.py", "fulfillment.py",
                "scripts/run_bmds2114_experiments.py")
CONDITIONS = ("default", "reward_only", "tuned")
IDENTITY_FIELDS = ("phase", "run_id", "configuration_id", "algorithm", "split", "training_seed")
NUMERIC_METRICS = (
    "completed", "joint_completion", "orders_completed", "throughput", "backlog", "depletions",
    "completion_cost_ticks", "steps", "energy", "blocked", "traffic_denials", "waits", "stall_ticks",
    "charge_ticks", "charge_added", "delivery_tick", "pickup_tick", "pack_tick", "second_delivery_tick",
    "second_pickup_tick", "second_pack_tick", "released", "unassigned", "queue_wait_ticks",
    "mean_cycle_ticks", "peak_queue", "packing_ticks", "assigned_robot_tick_share",
)
EPISODE_FIELDS = (
    "outcome", "reward", "epsilon", *NUMERIC_METRICS, "order", "second_order", "battery_case",
    "second_battery_case", "initial_charge", "end_charge", "layout", "release_tick", "workload",
    "first_item", "primary_denials", "scripted_denials", "first_denials", "second_denials",
    "first_waits", "second_waits", "robots_depleted", "replenished", "script_parked", "reward_breakdown_json",
)
RUN_FIELDS = (*IDENTITY_FIELDS, "first_stage", "episodes", "training_ticks", "training_seconds",
              "started_utc", "finished_training_utc", "policy_sha256", "reward_json", "hyperparameters_json")
TRIAL_FIELDS = (*IDENTITY_FIELDS, "trial_id", "evaluation_seed", "scenario_json",
                "evaluation_seconds", *EPISODE_FIELDS, "orders_json")
SUMMARY_FIELDS = ("phase", "stage", "candidate", "algorithm", "configuration_id", "selected",
                  "run_ids_json", "metric", "run_count", "case_count_per_run", "mean", "seed_sd")
COMPARISON_FIELDS = ("phase", "algorithm", "metric", "best_supported", "matched_seeds",
                     *(f"{condition}_{suffix}" for condition in CONDITIONS for suffix in ("mean", "seed_sd", "config_id")),
                     "reward_minus_default", "tuned_minus_reward", "tuned_minus_default", "paired_change_sd")
DECISION_FIELDS = ("phase", "stage", "candidate", "reference", "metric", "mean_advantage",
                   "paired_wins", "paired_losses", "sign_p", "supported")


@dataclass(frozen=True)
class Phase:
    environment: str
    ranking: tuple
    reward_variations: dict


PHASES = {
    "v0": Phase("navigation", ("completed", "-completion_cost_ticks", "-blocked", "-energy"),
                {"faster": {"time_cost": 0.5}, "fewer_invalid_moves": {"blocked_cost": 3.0}}),
    "v1": Phase("stocked_racks", ("completed", "-completion_cost_ticks", "-blocked", "-energy"),
                {"faster": {"time_cost": 0.5}, "fewer_invalid_moves": {"blocked_cost": 3.0}}),
    "v2": Phase("charging_dock", ("-depletions", "completed", "-completion_cost_ticks", "-energy"),
                {"less_energy": {"energy_cost": 0.2}, "protect_charge": {"failure_cost": 200.0}}),
    "v3": Phase("pack_and_stage", ("-depletions", "completed", "-completion_cost_ticks", "-energy"),
                {"faster": {"time_cost": 0.5}, "less_energy": {"energy_cost": 0.2}}),
    "v4": Phase("multiple_layouts", ("-depletions", "completed", "-completion_cost_ticks", "-energy"),
                {"faster": {"time_cost": 0.5}, "less_energy": {"energy_cost": 0.2}}),
    "v5": Phase("shared_aisles", ("-depletions", "completed", "-traffic_denials", "-stall_ticks",
                                 "-completion_cost_ticks", "-energy"),
                {"faster": {"time_cost": 0.5}, "protect_charge": {"failure_cost": 200.0}}),
    "v6": Phase("two_learning_robots", ("-depletions", "joint_completion", "orders_completed",
                                        "-traffic_denials", "-completion_cost_ticks", "-energy"),
                {"protect_charge": {"failure_cost": 200.0}, "faster": {"time_cost": 0.5}}),
    "v7": Phase("continuous_fulfillment", ("-depletions", "throughput", "-backlog", "-traffic_denials",
                                          "-stall_ticks", "-queue_wait_ticks", "-energy"),
                {"fewer_denials": {"blocked_cost": 2.0}, "less_energy": {"energy_cost": 0.2}}),
}


@dataclass(frozen=True)
class Configuration:
    algorithm: str
    reward: RewardWeights
    hyperparameters: dict

    @property
    def identifier(self):
        return digest(asdict(self))[:16]


@dataclass
class RunResult:
    run_id: str
    seed: int
    case_count: int
    metrics: dict


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(json_text(value).encode()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*arguments):
    return subprocess.check_output(("git", "-C", str(ROOT), *arguments), text=True).strip()


def run_type(phase):
    return {"v6": FleetRun, "v7": FulfillmentRun}.get(phase, TrainingRun)


def training_scenarios(phase):
    if phase == "v7":
        return SHIFT_CASES[::3]
    if phase == "v6":
        return FLEET_STANDARD_CASES
    return single_robot_cases(phase, held_out=False)


def single_robot_cases(phase, *, held_out):
    orders = (None,) if phase == "v0" else tuple(PICK_BAYS)
    starts = ((1, 4), (2, 5)) if held_out and phase in ("v0", "v1") else (None,)
    battery = None if phase in ("v0", "v1") else "low" if held_out and phase != "v4" else "full"
    layouts = (HELD_OUT_LAYOUT,) if held_out and phase == "v4" else (
        TRAINING_LAYOUTS if phase == "v4" else (ORIGINAL_LAYOUT,)
    )
    releases = SCRIPT_RELEASE_TICKS if phase == "v5" else (None,)
    return tuple(
        dict(order=order, battery_case=battery, layout=layout, release_tick=release, start=start)
        for order, start, layout, release in product(orders, starts, layouts, releases)
    )


def evaluation_cases(phase, split):
    held_out = split == "confirmation"
    if phase == "v7":
        scenarios = SHIFT_CASES[1:-1] if held_out else training_scenarios(phase)
        return tuple({"workload": workload, "first_item": item, "release_ticks": RELEASES[workload]}
                     for workload, item in scenarios)
    if phase == "v6":
        charges = (("full", "low"), ("low", "full")) if held_out else (("full", "full"),)
        return tuple({"order": item, "battery_case": first, "second_battery_case": second}
                     for item, (first, second) in product(PICK_BAYS, charges))
    return single_robot_cases(phase, held_out=held_out)


def default_hyperparameters(phase, algorithm):
    if algorithm in TABULAR_DEFAULTS:
        defaults = FLEET_Q_LEARNING_DEFAULTS if phase in ("v6", "v7") and algorithm == "q_learning" else (
            TABULAR_DEFAULTS[algorithm]
        )
        return defaults.copy()
    if algorithm == "dqn":
        return {"gamma": GAMMA, **EXPLORATION_DEFAULTS}
    if phase in ("v6", "v7"):
        return asdict(FleetPPOSettings())
    return {"gamma": GAMMA, **asdict(PPOSettings())}


def tuning_candidates(default):
    settings = default.hyperparameters
    parameter, factors = {
        "q_learning": ("alpha", (0.5, 0.25)),
        "sarsa": ("alpha", (0.5, 2)),
        "dqn": ("epsilon_min", (0.5, 2)),
        "ppo": ("actor_learning_rate", (0.5, 2)),
    }[default.algorithm]
    return {
        f"{parameter}_{settings[parameter] * factor:g}": replace(
            default, hyperparameters={**settings, parameter: settings[parameter] * factor},
        )
        for factor in factors
    }


def create_run(phase, configuration, seed, episodes):
    settings = configuration.hyperparameters.copy()
    if configuration.algorithm == "ppo" and phase not in ("v6", "v7"):
        settings.pop("gamma")
        settings = {"ppo_settings": PPOSettings(**settings)}
    if phase == "v4":
        settings["layout_training"] = "mixed"
    run = run_type(phase)(
        episodes=episodes, seed=seed, environment=PHASES[phase].environment,
        algorithm=configuration.algorithm, reward_weights=configuration.reward, **settings,
    )
    if phase == "v7":
        run.cases = training_scenarios(phase)
    return run


def frozen_trial(phase, run, case, evaluation_seed):
    if phase == "v7":
        scenario = (case["workload"], case["first_item"])
    elif phase == "v6":
        scenario = (case["order"], case["battery_case"], case["second_battery_case"])
    else:
        environment = run._warehouse(case["order"], case["battery_case"], case["layout"], case["release_tick"])
        if case["start"] is not None:
            environment.position = case["start"]
        result, _ = run._episode(environment, Random(evaluation_seed), 0.0, False, False, len(run.history))
        return result

    tie_breaks = None if run.policy else Random(evaluation_seed)
    result, frames = run._episode(scenario, learn=False, trace=True, random_source=tie_breaks)
    if phase == "v6":
        result["robots_depleted"] = sum(robot["outcome"] == "depleted" for robot in frames[-1]["fleet"])
    else:
        orders = frames[-1]["shift"]["orders"]
        assigned_ticks = sum(
            (order["delivery_tick"] or order["stranded_tick"] or SHIFT_TICKS) - order["assigned_tick"]
            for order in orders if order["assigned_tick"] is not None
        )
        result.update(assigned_robot_tick_share=assigned_ticks / (2 * SHIFT_TICKS), orders_json=json_text(orders))
    return result


def episode_metrics(phase, result):
    fields = {name: result[name] for name in EPISODE_FIELDS if name in result}
    if phase == "v7":
        fields["traffic_denials"] = result["first_denials"] + result["second_denials"]
    else:
        completed = int(result["outcome"] in SUCCESS_OUTCOMES)
        fields.update(completed=completed, completion_cost_ticks=result["steps"] if completed else HORIZON)
        if phase in ("v2", "v3", "v4", "v5", "v6"):
            fields["depletions"] = result.get("depletions", int(result["outcome"] == "depleted"))
        if phase == "v5":
            fields["traffic_denials"] = result["primary_denials"] + result["scripted_denials"]
        if phase == "v6":
            fields.update(joint_completion=completed, traffic_denials=result["first_denials"] + result["second_denials"])
    return {**fields, "reward_breakdown_json": json_text(result["breakdown"])}


def series(results, metric):
    return {result.seed: result.metrics[metric] for result in results if metric in result.metrics}


def seed_sd(values):
    return stdev(values) if len(values) > 1 else None


def paired_evidence(phase, candidate, reference):
    for ordering in PHASES[phase].ranking:
        metric = ordering.lstrip("-")
        direction = -1 if ordering.startswith("-") else 1
        left, right = series(candidate, metric), series(reference, metric)
        if left.keys() != right.keys() or not left:
            raise ValueError(f"Unmatched or missing ranking metric: {phase} {metric}")
        differences = [round(direction * (value - right[seed]), 9) for seed, value in left.items()]
        advantage = mean(differences)
        if abs(advantage) < 1e-9:
            continue
        wins = sum(value > 0 for value in differences)
        losses = sum(value < 0 for value in differences)
        count = wins + losses
        probability = min(1.0, 2 * sum(comb(count, index) for index in range(min(wins, losses) + 1)) / 2**count)
        same_direction = (wins > losses) == (advantage > 0)
        return dict(metric=metric, mean_advantage=advantage, paired_wins=wins, paired_losses=losses,
                    sign_p=probability, supported=probability <= SIGNIFICANCE and same_direction)
    return dict(supported=False)


def validation_rank(phase, results):
    return tuple(
        round(mean(series(results, ordering.lstrip("-")).values()), 9) * (-1 if ordering.startswith("-") else 1)
        for ordering in PHASES[phase].ranking
    )


class PhaseExperiment:
    def __init__(self, phase, label, output, episodes, seeds):
        self.phase = phase
        self.label = label
        self.output = output
        self.episodes = episodes
        self.seeds = seeds
        self.runs = {}
        self.files = {}
        self.writers = {}

    def collect(self):
        fields = {
            "runs": RUN_FIELDS, "training": (*IDENTITY_FIELDS, "episode", *EPISODE_FIELDS),
            "trials": TRIAL_FIELDS, "summary": SUMMARY_FIELDS, "before-after": COMPARISON_FIELDS,
            "decisions": DECISION_FIELDS,
        }
        with ExitStack() as stack:
            for name, columns in fields.items():
                path = self.output / f"{self.label}-{self.phase}-{name}.csv"
                stream = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
                self.files[name] = stream
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                self.writers[name] = writer
            self.compare_configurations()
        return len(self.runs)

    def repeat(self, configuration, split, stage):
        return [self.train_once(configuration, split, stage, seed) for seed in self.seeds[split]]

    def train_once(self, configuration, split, stage, seed):
        config_id = configuration.identifier
        run_id = f"{self.label}-{self.phase}-{split}-{configuration.algorithm}-{config_id}-{seed}"
        if run_id in self.runs:
            return self.runs[run_id]
        identity = dict(phase=self.phase, run_id=run_id, configuration_id=config_id,
                        algorithm=configuration.algorithm, split=split, training_seed=seed)
        phase = self.phase
        started = utc_now()
        start_time = perf_counter()
        run = create_run(phase, configuration, seed, self.episodes)
        run.advance(run.total)
        training_seconds = perf_counter() - start_time
        finished_training = utc_now()
        agents = (run.agent,) if phase not in ("v6", "v7") else ((run.policy,) if run.policy else run.agents)
        policy_hash = digest([policy_snapshot(agent) for agent in agents])
        for episode in run.history:
            self.writers["training"].writerow(
                {**identity, "episode": episode["episode"], **episode_metrics(phase, episode)},
            )
        cases = evaluation_cases(phase, split)
        trial_rows = []
        for index, case in enumerate(cases, 1):
            evaluation_seed = (9600 if split == "confirmation" else 8600) + index
            evaluation_start = perf_counter()
            result = frozen_trial(phase, run, case, evaluation_seed)
            elapsed = perf_counter() - evaluation_start
            metrics = episode_metrics(phase, result)
            self.writers["trials"].writerow({
                **identity, "trial_id": f"{run_id}-{index:02d}", "evaluation_seed": evaluation_seed,
                "scenario_json": json_text(case), "evaluation_seconds": elapsed,
                **metrics, "orders_json": result.get("orders_json"),
            })
            trial_rows.append(metrics)
        metrics = {}
        for metric in NUMERIC_METRICS:
            values = [trial[metric] for trial in trial_rows if trial.get(metric) is not None]
            if values:
                metrics[metric] = mean(values)
        training_ticks = sum(episode["steps"] for episode in run.history)
        metrics.update(training_ticks=training_ticks, training_seconds=training_seconds)
        self.writers["runs"].writerow({
            **identity, "first_stage": stage, "episodes": self.episodes, "training_ticks": training_ticks,
            "training_seconds": training_seconds, "started_utc": started, "finished_training_utc": finished_training,
            "policy_sha256": policy_hash, "reward_json": json_text(asdict(configuration.reward)),
            "hyperparameters_json": json_text(configuration.hyperparameters),
        })
        for name in ("training", "trials", "runs"):
            self.files[name].flush()
        saved = RunResult(run_id, seed, len(cases), metrics)
        self.runs[run_id] = saved
        return saved

    def summarize(self, stage, candidate, configuration, results, selected):
        for metric in (*NUMERIC_METRICS, "training_ticks", "training_seconds"):
            values = series(results, metric)
            if values:
                self.writers["summary"].writerow(dict(
                    phase=self.phase, stage=stage, candidate=candidate, algorithm=configuration.algorithm,
                    configuration_id=configuration.identifier, selected=selected,
                    run_ids_json=json_text([result.run_id for result in results]), metric=metric,
                    run_count=len(values), case_count_per_run=results[0].case_count,
                    mean=mean(values.values()), seed_sd=seed_sd(values),
                ))

    def select_change(self, stage, candidates, results, reference):
        eligible = [reference]
        for candidate in candidates:
            if candidate == reference:
                continue
            evidence = paired_evidence(self.phase, results[candidate], results[reference])
            self.writers["decisions"].writerow(dict(
                phase=self.phase, stage=stage, candidate=candidate, reference=reference, **evidence,
            ))
            if evidence["supported"] and evidence["mean_advantage"] > 0:
                eligible.append(candidate)
        return max(eligible, key=lambda name: validation_rank(self.phase, results[name]))

    def compare_configurations(self):
        phase = self.phase
        reward = run_type(phase).reward_weights
        defaults = {algorithm: Configuration(algorithm, reward, default_hyperparameters(phase, algorithm))
                    for algorithm in ALGORITHMS}
        baseline = {algorithm: self.repeat(config, "validation", "baseline")
                    for algorithm, config in defaults.items()}
        leader = max(ALGORITHMS, key=lambda algorithm: validation_rank(phase, baseline[algorithm]))
        for algorithm in ALGORITHMS:
            self.summarize("baseline", algorithm, defaults[algorithm], baseline[algorithm], algorithm == leader)
        print(f"{phase} provisional leader: {leader}", flush=True)

        profiles = {"default": defaults[leader], **{
            name: replace(defaults[leader], reward=replace(reward, **changes))
            for name, changes in PHASES[phase].reward_variations.items()
        }}
        rewards = {name: self.repeat(config, "validation", "reward_search") for name, config in profiles.items()}
        chosen_profile = self.select_change("reward_search", profiles, rewards, "default")
        for name, config in profiles.items():
            self.summarize("reward_search", name, config, rewards[name], name == chosen_profile)
        reward_only = {algorithm: replace(config, reward=profiles[chosen_profile].reward)
                       for algorithm, config in defaults.items()}
        print(f"{phase} selected reward: {chosen_profile}", flush=True)

        for algorithm, config in reward_only.items():
            results = self.repeat(config, "validation", "reward_check")
            self.summarize("reward_check", chosen_profile, config, results, True)

        tuned = {}
        for algorithm, config in reward_only.items():
            candidates = {"default_hyperparameters": config, **tuning_candidates(config)}
            trials = {name: self.repeat(candidate, "validation", "tuning") for name, candidate in candidates.items()}
            stage = f"tuning_{algorithm}"
            chosen = self.select_change(stage, candidates, trials, "default_hyperparameters")
            tuned[algorithm] = candidates[chosen]
            for name, candidate in candidates.items():
                self.summarize(stage, name, candidate, trials[name], name == chosen)

        frozen = {
            algorithm: dict(zip(CONDITIONS, (defaults[algorithm], reward_only[algorithm], tuned[algorithm])))
            for algorithm in ALGORITHMS
        }
        held_out = {}
        for algorithm, conditions in frozen.items():
            held_out[algorithm] = {}
            for name, config in conditions.items():
                results = self.repeat(config, "confirmation", name)
                self.summarize("confirmation", name, config, results, True)
                held_out[algorithm][name] = results
        self.compare_confirmation(frozen, held_out)

    def compare_confirmation(self, frozen, held_out):
        defeated = set()
        for candidate, reference in combinations(ALGORITHMS, 2):
            evidence = paired_evidence(self.phase, held_out[candidate]["tuned"], held_out[reference]["tuned"])
            self.writers["decisions"].writerow(dict(
                phase=self.phase, stage="confirmation_rank", candidate=candidate, reference=reference, **evidence,
            ))
            if evidence["supported"]:
                defeated.add(reference if evidence["mean_advantage"] > 0 else candidate)
        for algorithm, conditions in held_out.items():
            for metric in NUMERIC_METRICS:
                self.write_comparison(algorithm, frozen[algorithm], conditions, metric, algorithm not in defeated)
        supported = ", ".join(algorithm for algorithm in ALGORITHMS if algorithm not in defeated)
        print(f"{self.phase} confirmation best-supported set: {supported}", flush=True)

    def write_comparison(self, algorithm, configs, results, metric, best_supported):
        by_condition = {name: series(result, metric) for name, result in results.items()}
        if not any(by_condition.values()):
            return
        cells = {}
        for name, values in by_condition.items():
            cells.update({f"{name}_mean": mean(values.values()) if values else None,
                          f"{name}_seed_sd": seed_sd(values), f"{name}_config_id": configs[name].identifier})
        shared = set.intersection(*(set(values) for values in by_condition.values()))
        default, reward, tuned = (by_condition[name] for name in CONDITIONS)
        if shared:
            overall = [tuned[seed] - default[seed] for seed in sorted(shared)]
            cells.update(reward_minus_default=mean(reward[seed] - default[seed] for seed in sorted(shared)),
                         tuned_minus_reward=mean(tuned[seed] - reward[seed] for seed in sorted(shared)),
                         tuned_minus_default=mean(overall), paired_change_sd=seed_sd(overall))
        self.writers["before-after"].writerow(dict(
            phase=self.phase, algorithm=algorithm, metric=metric, best_supported=best_supported,
            matched_seeds=len(shared), **cells,
        ))


def study_manifest(arguments, seeds):
    return {
        "study": arguments.label, "mode": "smoke" if arguments.smoke else "study", "started_utc": utc_now(),
        "git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "source_status": git("--no-optional-locks", "status", "--porcelain", "--", *SOURCE_FILES),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
        "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "episodes": arguments.episodes, "training_seeds": seeds,
        "checkpoint": "Final fitted policy only. Recreate with the recorded configuration and seed.",
        "evaluation": "Frozen greedy actions. Exact action ties use the recorded trial seed; fleet PPO uses its native greedy rule.",
        "metric_priority": "Higher is better unless prefixed with minus. Depletion ranks first where battery is modelled.",
        "completion_cost_ticks": "Completion ticks for success; the phase horizon for all failed missions.",
        "throughput": "Completed orders per 100 shift ticks.",
        "seed_aggregation": "Average cases within each trained policy, then report mean and sample SD across policies.",
        "validation_rule": "Baseline leader uses lexicographic mean metrics, with ties resolved by shortlist order. "
                           "Reward and tuning each require paired support against the default and retain the default on ties.",
        "confirmation_rule": "Compare tuned candidates on the first ranking metric with a nonzero paired mean. "
                             "A candidate is in the best-supported set if no pairwise comparison decisively defeats it. "
                             "When more than one qualifies, report a tie. Tests are exploratory and unadjusted.",
        "paired_rule": f"Two-sided exact sign test at p <= {SIGNIFICANCE}, omitting zero differences. "
                       "The paired mean and majority direction must agree for a decision.",
        "cases": {
            phase: {
                **asdict(PHASES[phase]), "training": training_scenarios(phase),
                "validation": evaluation_cases(phase, "validation"),
                "confirmation": evaluation_cases(phase, "confirmation"),
                "default_reward": asdict(run_type(phase).reward_weights),
                "default_hyperparameters": {algorithm: default_hyperparameters(phase, algorithm)
                                            for algorithm in ALGORITHMS},
            }
            for phase in arguments.phase
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Unique filename prefix for this batch")
    parser.add_argument("--phase", choices=tuple(PHASES), nargs="+", default=list(PHASES))
    parser.add_argument("--smoke", action="store_true", help="Exercise the workflow with one seed per split")
    parser.add_argument("--episodes", type=int, help="Common training budget for each run")
    parser.add_argument("--output-dir", type=Path, help="Existing directory for all outputs; defaults to download.csv")
    arguments = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", arguments.label):
        parser.error("--label must contain 1–40 lowercase letters, digits, underscores or hyphens")
    if len(set(arguments.phase)) != len(arguments.phase):
        parser.error("select each phase at most once")
    if arguments.episodes is None and arguments.smoke:
        arguments.episodes = 6
    if arguments.episodes is None or arguments.episodes < 1:
        parser.error("provide a positive --episodes budget or use --smoke")
    output = arguments.output_dir or Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent / "download.csv"
    if not output.is_dir():
        parser.error(f"output directory does not exist: {output}")
    seeds = {"validation": DEVELOPMENT_SEEDS, "confirmation": CONFIRMATION_SEEDS}
    if arguments.smoke:
        seeds = {name: values[:1] for name, values in seeds.items()}
    manifest = study_manifest(arguments, seeds)
    manifest["status"] = "running"
    manifest["completed_phases"] = {}
    manifest_path = output / f"{arguments.label}-manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    try:
        for phase in arguments.phase:
            experiment = PhaseExperiment(phase, arguments.label, output, arguments.episodes, seeds)
            manifest["completed_phases"][phase] = experiment.collect()
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest["finished_utc"] = utc_now()
        temporary_path = manifest_path.with_suffix(".json.tmp")
        with temporary_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
        temporary_path.replace(manifest_path)
    print(f"Results: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
