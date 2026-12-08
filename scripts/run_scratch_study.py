"""Train the four shortlisted learners and export matched V0–V7 study runs."""

import argparse
import csv
import json
import platform
import re
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import policy_snapshot
from dashboard_api import DashboardSession, evaluation_agents, run_type_for
from fleet import FLEET_CASES, FleetRun
from fulfillment import CASES as SHIFT_CASES, SHIFT_TICKS, FulfillmentRun, FulfillmentWarehouse
from scripts.build_hosted_dashboard import simulator_provenance
from warehouse import ENERGY_SCALE, HELD_OUT_LAYOUT, HORIZON, ORIGINAL_LAYOUT, PICK_BAYS, SCRIPT_RELEASE_TICKS, TrainingRun


ALGORITHMS = ("q_learning", "sarsa", "dqn", "ppo")
PHASES = dict(zip(
    (f"v{index}" for index in range(8)),
    (*TrainingRun.environments, FleetRun.environment, FulfillmentRun.environment),
))
SEEDS = {"development": (6101, 6113, 6121, 6131), "confirmation": (7103, 7109, 7121, 7127)}
METRICS = ("passed", "orders_completed", "depletions", "blocked", "stalls", "denials", "cost_ticks", "energy")
KEYS = ("phase", "split", "stage", "algorithm", "configuration", "fit_id")


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(json_text(value).encode()).hexdigest()[:16]


class HeldOutShift(FulfillmentWarehouse):
    release_offset = -3

    def __init__(self, workload, first_item):
        super().__init__(workload, first_item)
        self.schedule = tuple((tick + self.release_offset if tick else 0, item) for tick, item in self.schedule)


class ReplicationShift(HeldOutShift):
    release_offset = 1


def evaluation_panel(phase, split, replication=False):
    held_out = split == "confirmation"
    if phase == "v7":
        offset = (ReplicationShift if replication else HeldOutShift).release_offset if held_out else 0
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
    source = Random(seed)
    if phase == "v7":
        world_type = {0: FulfillmentWarehouse, HeldOutShift.release_offset: HeldOutShift,
                      ReplicationShift.release_offset: ReplicationShift}
        run.warehouse_type = world_type[case["release_offset_after_tick_zero"]]
        result, frames = run._episode(tuple(case["shift"]), learn=False, trace=True, random_source=source)
        return {**result, "orders": frames[-1]["shift"]["orders"]}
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
    passed = (orders >= 4 if phase == "v7" else completed) and not (depletions or blocked or stalls)
    if phase == "v7":
        cost = result.get("mean_cycle_ticks") or SHIFT_TICKS
    else:
        cost = result["steps"] if completed else HORIZON + 1
    return dict(passed=int(passed), orders_completed=orders, depletions=depletions, blocked=blocked,
                stalls=stalls, denials=denials, cost_ticks=cost, energy=result["energy"])


def rank(rows):
    return tuple(mean(row[metric] for row in rows) * direction for metric, direction in (
        ("passed", 1), ("orders_completed", 1), ("depletions", -1),
        ("cost_ticks", -1), ("energy", -1), ("denials", -1),
    ))


def tuned_options(phase, config):
    algorithm = config["algorithm"]
    if algorithm in ("q_learning", "sarsa"):
        return ({**config, "alpha": alpha, "epsilon_min": epsilon}
                for alpha, epsilon in ((0.12, 0.10), (0.45, 0.05)))
    if algorithm == "dqn":
        return ({**config, "epsilon_min": epsilon, "decay_fraction": decay}
                for epsilon, decay in ((0.10, 0.6), (0.20, 0.9)))
    if phase in ("v6", "v7"):
        return ({**config, "actor_learning_rate": rate, "rollout_episodes": batch}
                for rate, batch in ((0.004, 5), (0.008, 10)))
    return ({**config, "episodes": min(3000, config["episodes"] * multiplier)} for multiplier in (2, 3))


class Study:
    def __init__(self, phase, writers, seeds, episodes, replication):
        self.phase = phase
        self.writers = writers
        self.seeds = seeds
        self.episodes = episodes
        self.replication = replication
        self.fits = {}

    def trials(self, config, split, stage):
        identifier = digest(config)
        panel = evaluation_panel(self.phase, split, self.replication)
        rows = []
        for seed in self.seeds[split]:
            fit_id = digest((split, seed, config))
            keys = dict(phase=self.phase, split=split, stage=stage, algorithm=config["algorithm"],
                        configuration=identifier, fit_id=fit_id)
            if fit_id not in self.fits:
                start = perf_counter()
                session = DashboardSession()
                resolved = session.dispatch("start", {**config, "seed": seed})["config"]
                run = session.run
                run.advance(run.total)
                self.writers["runs"].writerow(dict(
                    **keys, seed=seed, episodes=run.total, ticks=sum(row["steps"] for row in run.history),
                    seconds=round(perf_counter() - start, 4), config_json=json_text(resolved),
                    policy_sha256=sha256(json_text([policy_snapshot(agent) for agent in evaluation_agents(run)]).encode()).hexdigest(),
                ))
                for episode in run.history:
                    self.writers["training"].writerow(dict(**keys, seed=seed, episode=episode["episode"],
                                                          result_json=json_text(episode)))
                self.fits[fit_id] = []
                for index, case in enumerate(panel):
                    evaluation_seed = 8201 + index + seed * 101
                    result = frozen_result(self.phase, run, case, evaluation_seed)
                    self.fits[fit_id].append(dict(
                        seed=seed, case=index, evaluation_seed=evaluation_seed, scenario_json=json_text(case),
                        result_json=json_text(result), **score_trial(self.phase, result),
                    ))
            for trial in self.fits[fit_id]:
                self.writers["trials"].writerow(dict(**keys, **trial))
                rows.append(trial)
        self.writers["summary"].writerow(dict(
            phase=self.phase, split=split, stage=stage, algorithm=config["algorithm"], configuration=identifier,
            trials=len(rows), passes=sum(row["passed"] for row in rows), all_checks=int(all(row["passed"] for row in rows)),
            **{metric: mean(row[metric] for row in rows) for metric in METRICS},
        ))
        return rows

    def collect(self):
        env = PHASES[self.phase]
        reward = asdict(run_type_for(env).reward_weights)
        common = {"environment": env, "episodes": self.episodes, "reward_weights": reward}
        if self.phase == "v4":
            common["layout_training"] = "mixed"
        default = {algo: {**common, "algorithm": algo} for algo in ALGORITHMS}
        baselines = {algo: self.trials(config, "development", "baseline") for algo, config in default.items()}
        leader = max(baselines, key=lambda algo: rank(baselines[algo]))
        candidates = [(default[leader], baselines[leader])]
        reward_changes = (("delivery_reward", 2), ("failure_cost", 0.5)) if self.replication else (
            ("time_cost", 1.5), ("energy_cost", 1.5)
        )
        for weight, factor in reward_changes:
            config = {**default[leader], "reward_weights": {**reward, weight: round(reward[weight] * factor, 6)}}
            candidates.append((config, self.trials(config, "development", f"reward_{weight}")))
        chosen_reward = max(candidates, key=lambda item: rank(item[1]))[0]["reward_weights"]
        reward_only = {algo: {**config, "reward_weights": chosen_reward} for algo, config in default.items()}
        tuned = {}
        for algo, config in reward_only.items():
            candidates = [(config, self.trials(config, "development", "reward_check"))]
            for number, candidate in enumerate(tuned_options(self.phase, config), 1):
                candidates.append((candidate, self.trials(candidate, "development", f"tuning_{number}")))
            if self.phase in ("v2", "v3", "v4", "v5", "v6"):
                settings = max(candidates, key=lambda item: rank(item[1]))[0]
                candidate = {**settings, "battery_protocol": "low"}
                candidates.append((candidate, self.trials(candidate, "development", "tuning_low_charge")))
            tuned[algo] = max(candidates, key=lambda item: rank(item[1]))[0]
        ranked = {}
        for algo in ALGORITHMS:
            self.trials(default[algo], "confirmation", "default")
            self.trials(reward_only[algo], "confirmation", "reward_only")
            ranked[algo] = self.trials(tuned[algo], "confirmation", "tuned")
        best = max(ranked, key=lambda algo: rank(ranked[algo]))
        passed = sum(row["passed"] for row in ranked[best])
        print(f"{self.phase}: validation leader {leader}; confirmation {best} {passed}/{len(ranked[best])}", flush=True)
        return dict(validation_leader=leader, reward=chosen_reward, best=best, passes=passed, trials=len(ranked[best]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--phase", choices=tuple(PHASES), nargs="+", default=tuple(PHASES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seeds", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--replication", action="store_true", help="Use fresh seeds and alternate confirmation cases.")
    args = parser.parse_args()
    if not 25 <= args.episodes <= 3000 or not args.output.is_dir() or not re.fullmatch(r"[a-z0-9-]+", args.label):
        parser.error("Use 25–3000 episodes, an existing output directory, and a lowercase label.")
    offset = 100 if args.replication else 0
    seeds = {split: tuple(seed + offset for seed in values[:args.seeds]) for split, values in SEEDS.items()}
    fields = {
        "runs": (*KEYS, "seed", "episodes", "ticks", "seconds", "config_json", "policy_sha256"),
        "training": (*KEYS, "seed", "episode", "result_json"),
        "trials": (*KEYS, "seed", "case", "evaluation_seed", "scenario_json", "result_json", *METRICS),
        "summary": (*KEYS[:-1], "trials", "passes", "all_checks", *METRICS),
    }
    manifest = {
        "engine": simulator_provenance(), "python": platform.python_version(), "episodes": args.episodes,
        "seeds": seeds, "replication": args.replication, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    with (args.output / f"{args.label}-manifest.json").open("x", encoding="utf-8") as target, ExitStack() as stack:
        writers = {}
        streams = []
        for name, columns in fields.items():
            stream = stack.enter_context((args.output / f"{args.label}-{name}.csv").open("x", encoding="utf-8", newline=""))
            streams.append(stream)
            writers[name] = csv.DictWriter(stream, fieldnames=columns)
            writers[name].writeheader()
        manifest["phases"] = {}
        try:
            for phase in args.phase:
                manifest["phases"][phase] = Study(phase, writers, seeds, args.episodes, args.replication).collect()
                for stream in streams:
                    stream.flush()
        except BaseException:
            manifest["status"] = "interrupted"
            raise
        else:
            manifest["status"] = "complete"
        finally:
            json.dump(manifest, target, indent=2)
            target.write("\n")


if __name__ == "__main__":
    main()
