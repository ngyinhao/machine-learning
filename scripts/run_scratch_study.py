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
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import policy_snapshot
from dashboard_api import DashboardSession, evaluation_agents, run_type_for
from scripts.build_hosted_dashboard import simulator_provenance
from study_evaluation import PHASES


ALGORITHMS = ("q_learning", "sarsa", "dqn", "ppo")
SEEDS = {"development": (6101, 6113, 6121, 6131), "confirmation": (7103, 7109, 7121, 7127)}
METRICS = ("passed", "orders_completed", "depletions", "blocked", "stalls", "denials", "cost_ticks", "energy")
KEYS = ("phase", "split", "stage", "algorithm", "configuration", "fit_id")


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(json_text(value).encode()).hexdigest()[:16]


def rank(rows):
    return tuple(mean(row[metric] for row in rows) * direction for metric, direction in (
        ("passed", 1), ("orders_completed", 1), ("depletions", -1),
        ("cost_ticks", -1), ("energy", -1), ("denials", -1),
    ))


def tuned_options(phase, config, expanded=False):
    algorithm = config["algorithm"]
    if algorithm in ("q_learning", "sarsa"):
        yield {**config, "alpha": 0.12, "epsilon_min": 0.10}
        yield {**config, "alpha": 0.45, "epsilon_min": 0.05}
        if expanded:
            yield {**config, "gamma": 0.995, "initial_q": 5, "epsilon_min": 0.15}
    elif algorithm == "dqn":
        yield {**config, "epsilon_min": 0.10, "decay_fraction": 0.6}
        yield {**config, "epsilon_min": 0.20, "decay_fraction": 0.9}
        if expanded:
            yield {**config, "epsilon_min": 0.01, "decay_fraction": 0.98}
    elif phase in ("v6", "v7"):
        yield {**config, "actor_learning_rate": 0.004, "rollout_episodes": 5}
        yield {**config, "actor_learning_rate": 0.008, "rollout_episodes": 10}
        if expanded:
            yield {**config, "gamma": 0.995, "actor_learning_rate": 0.002, "rollout_episodes": 10}
    else:
        for multiplier in (2, 3):
            yield {**config, "episodes": min(3000, config["episodes"] * multiplier)}


class Study:
    def __init__(self, phase, writers, seeds, episodes, replication, service_rewards, expanded):
        self.phase = phase
        self.writers = writers
        self.seeds = seeds
        self.episodes = episodes
        self.replication = replication
        self.service_rewards = service_rewards
        self.expanded = expanded
        self.fits = {}

    def trials(self, config, split, stage):
        identifier = digest(config)
        panel = split if split == "development" else "replication" if self.replication else "initial"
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
                evaluation = session.dispatch("study-evaluate", {"run_id": session.run_id, "panel": panel})
                self.fits[fit_id] = [dict(
                    seed=seed, case=trial["case"], evaluation_seed=trial["evaluation_seed"],
                    scenario_json=json_text(trial["scenario"]), result_json=json_text(trial["result"]),
                    **{metric: trial[metric] for metric in METRICS},
                ) for trial in evaluation["trials"]]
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
        if self.service_rewards and self.phase != "v0":
            for value in (5, 20, 60):
                service = {"pickup_reward": value}
                if self.phase not in ("v1", "v2"):
                    service["packing_reward"] = value
                config = {**default[leader], "reward_weights": {**reward, **service}}
                candidates.append((config, self.trials(config, "development", f"reward_service_{value}")))
            if self.expanded and self.phase not in ("v1", "v2"):
                for name, pickup, packing in (("pickup", 20, 0), ("packing", 0, 20)):
                    config = {**default[leader], "reward_weights": {
                        **reward, "pickup_reward": pickup, "packing_reward": packing,
                    }}
                    candidates.append((config, self.trials(config, "development", f"reward_{name}_only")))
        chosen_reward = max(candidates, key=lambda item: rank(item[1]))[0]["reward_weights"]
        reward_only = {algo: {**config, "reward_weights": chosen_reward} for algo, config in default.items()}
        tuned = {}
        for algo, config in reward_only.items():
            candidates = [(config, self.trials(config, "development", "reward_check"))]
            for number, candidate in enumerate(tuned_options(self.phase, config, self.expanded), 1):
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
    parser.add_argument("--service-rewards", action="store_true", help="Screen pickup and packing rewards on development cases.")
    parser.add_argument("--expanded", action="store_true", help="Use fresh seeds and a wider tuning grid.")
    args = parser.parse_args()
    if not 25 <= args.episodes <= 3000 or not args.output.is_dir() or not re.fullmatch(r"[a-z0-9-]+", args.label):
        parser.error("Use 25–3000 episodes, an existing output directory, and a lowercase label.")
    offset = 300 if args.expanded else 200 if args.service_rewards else 100 if args.replication else 0
    seeds = {split: tuple(seed + offset for seed in values[:args.seeds]) for split, values in SEEDS.items()}
    fields = {
        "runs": (*KEYS, "seed", "episodes", "ticks", "seconds", "config_json", "policy_sha256"),
        "training": (*KEYS, "seed", "episode", "result_json"),
        "trials": (*KEYS, "seed", "case", "evaluation_seed", "scenario_json", "result_json", *METRICS),
        "summary": (*KEYS[:-1], "trials", "passes", "all_checks", *METRICS),
    }
    manifest = {
        "engine": simulator_provenance(), "python": platform.python_version(), "episodes": args.episodes,
        "seeds": seeds, "replication": args.replication, "service_rewards": args.service_rewards,
        "expanded": args.expanded,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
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
                manifest["phases"][phase] = Study(
                    phase, writers, seeds, args.episodes, args.replication, args.service_rewards, args.expanded,
                ).collect()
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
