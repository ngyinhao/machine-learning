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
from dashboard_api import MAX_EPISODES, DashboardSession, evaluation_agents, run_type_for
from scripts.build_hosted_dashboard import simulator_provenance
from study_evaluation import OPERATIONS_PHASES, PHASES


ALGORITHMS = ("q_learning", "sarsa", "dqn", "ppo")
SEEDS = {"development": (6101, 6113, 6121, 6131), "confirmation": (7103, 7109, 7121, 7127)}
METRICS = ("passed", "orders_completed", "depletions", "blocked", "stalls", "denials", "cost_ticks", "energy")
KEYS = ("phase", "split", "stage", "algorithm", "configuration", "fit_id")
FACTORED_SEEDS = {"development": (7187, 7193, 7207, 7229), "confirmation": (8231, 8243)}
CHECKPOINT_SEEDS = {"development": (7253, 7277, 7291), "confirmation": (8423, 8443)}
OPERATIONS_SEEDS = {"development": (9263, 9277, 9293, 9299), "confirmation": (9413, 9421, 9431, 9433)}


def factored_fulfillment_configs(episodes):
    environment = PHASES["v7"]
    default = dict(environment=environment, episodes=episodes, algorithm="sarsa")
    weights = {**asdict(run_type_for(environment).reward_weights),
               "pickup_reward": 35, "queue_reward": 60, "packing_reward": 80, "return_reward": 120,
               "delivery_reward": 250, "blocked_cost": 12, "failure_cost": 150, "time_cost": 1,
               "energy_cost": 3, "charge_reward": 3}
    reward_only = {**default, "reward_weights": weights}
    tuned = {**reward_only, "local_peer_state": True, "individual_rewards": True, "varied_shift_charge": True,
             "alpha": 0.3, "gamma": 0.995, "epsilon_min": 0.01, "decay_fraction": 0.5, "initial_q": 0}
    factored = {**tuned, "factored_sarsa": True}
    return {"default": default, "reward_only": reward_only, "matched_single_table": tuned, "factored": factored,
            "selected_checkpoint": {**factored, "select_v7_checkpoint": True}}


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


def operations_options(phase, config):
    algorithm = config["algorithm"]
    common = {**config, "battery_protocol": "varied"}
    settings = {
        "q_learning": (
            {"alpha": 0.25, "gamma": 0.99, "initial_q": 0, "epsilon_min": 0.05, "decay_fraction": 0.8},
            {"alpha": 0.35, "gamma": 0.995, "initial_q": 0, "epsilon_min": 0.025, "decay_fraction": 0.65},
        ),
        "sarsa": (
            {"alpha": 0.25, "gamma": 0.99, "initial_q": 0, "epsilon_min": 0.05, "decay_fraction": 0.8},
            {"alpha": 0.35, "gamma": 0.995, "initial_q": 0, "epsilon_min": 0.025, "decay_fraction": 0.65},
        ),
        "dqn": ({"epsilon_min": 0.05, "decay_fraction": 0.8}, {"epsilon_min": 0.12, "decay_fraction": 0.65}),
        "ppo": (
            ({"actor_learning_rate": 0.004, "rollout_episodes": 5},
             {"actor_learning_rate": 0.008, "rollout_episodes": 10})
            if phase == "v6" else ({}, {"actor_learning_rate": 0.2, "critic_learning_rate": 0.15, "gamma": 0.99})
        ),
    }[algorithm]
    for index, setting in enumerate(settings):
        bands = {"v4": (8, 6), "v5": (6, 5)}.get(phase, (6, 4) if algorithm == "ppo" else (4, 5))
        values = {**common, **setting}
        if phase != "v6" and algorithm != "dqn":
            values["charge_bucket"] = bands[index]
        if phase != "v3":
            values["compact_observation"] = True
        if phase == "v6":
            values["individual_rewards"] = True
        yield values
        if phase == "v4":
            yield {**values, "layout_training": "generated", "select_layout_checkpoint": True}
        elif phase == "v5":
            yield {**values, "compact_observation": False}
        elif phase == "v6":
            yield {**values, "select_fleet_checkpoint": True}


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

    def trials(self, config, split, stage, panel=None):
        identifier = digest(config)
        if panel is None:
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

    def collect_operations_development(self):
        environment = PHASES[self.phase]
        defaults = asdict(run_type_for(environment).reward_weights)
        panel = "operations-development"
        common = dict(environment=environment, episodes=self.episodes, reward_weights=defaults)
        if self.phase == "v4":
            common["layout_training"] = "mixed"
        baselines = {algorithm: {**common, "algorithm": algorithm} for algorithm in ALGORITHMS}
        baseline_scores = {algorithm: self.trials(config, "development", "default", panel)
                           for algorithm, config in baselines.items()}
        leader = max(baseline_scores, key=lambda algorithm: rank(baseline_scores[algorithm]))
        rewards = (
            {**defaults, "pickup_reward": 30, "packing_reward": 60, "delivery_reward": 200, "failure_cost": 75},
            {**defaults, "pickup_reward": 60, "packing_reward": 80, "delivery_reward": 250, "failure_cost": 150},
        )
        if self.phase in ("v4", "v5", "v6"):
            rewards += ({**rewards[0], "charge_reward": 0.5, "time_cost": 0.5, "failure_cost": 100},)
        reward_probes = [(defaults, baseline_scores[leader])]
        for index, weights in enumerate(rewards, 1):
            config = {**baselines[leader], "reward_weights": weights}
            reward_probes.append((weights, self.trials(config, "development", f"reward_candidate_{index}", panel)))
        chosen = max(reward_probes, key=lambda item: rank(item[1]))[0]
        frozen = {}
        for algorithm, default in baselines.items():
            reward_only = {**default, "reward_weights": chosen}
            reward_scores = self.trials(reward_only, "development", "reward_only", panel)
            candidates = [(reward_only, reward_scores)]
            for index, config in enumerate(operations_options(self.phase, reward_only), 1):
                candidates.append((config, self.trials(config, "development", f"tuning_{index}", panel)))
            tuned, rows = max(candidates, key=lambda item: rank(item[1]))
            frozen[algorithm] = {"default": default, "reward_only": reward_only, "tuned": tuned}
            print(f"{self.phase} {algorithm}: development {sum(row['passed'] for row in rows)}/{len(rows)}", flush=True)
        return {"validation_leader": leader, "reward": chosen, "frozen_configurations": frozen}

    def collect_operations_confirmation(self, frozen):
        panel = "operations-replication" if self.replication else "operations-confirmation"
        results = {}
        for algorithm in ALGORITHMS:
            results[algorithm] = {}
            for stage in ("default", "reward_only", "tuned"):
                config = frozen[algorithm][stage]
                rows = self.trials(config, "confirmation", stage, panel)
                results[algorithm][stage] = rows
                print(f"{self.phase} {algorithm} {stage}: confirmation "
                      f"{sum(row['passed'] for row in rows)}/{len(rows)}", flush=True)
        ranked = {algorithm: max(stages, key=lambda stage: rank(stages[stage])) for algorithm, stages in results.items()}
        best = max(ranked, key=lambda algorithm: rank(results[algorithm][ranked[algorithm]]))
        rows = results[best][ranked[best]]
        return {"best": best, "stage": ranked[best], "passes": sum(row["passed"] for row in rows), "trials": len(rows)}

    def collect_charging_diagnostic(self):
        environment = PHASES[self.phase]
        defaults = asdict(run_type_for(environment).reward_weights)
        reward = {**defaults, "pickup_reward": 30, "delivery_reward": 200, "failure_cost": 75}
        learners = (
            ("q_learning", 0.35, 0.99, 0.10, 5),
            ("q_learning", 0.20, 0.995, 0.03, 0),
            ("sarsa", 0.25, 0.99, 0.05, 0),
            ("q_learning", 0.50, 0.98, 0.05, 60),
        )
        candidates = []
        protocol = "varied" if self.expanded else "mixed"
        intervals = (2, 3, 4, 5, 6, 8, 10, 15) if self.expanded else (5, 10, 2, 20, 0)
        if self.expanded:
            learners = (
                ("sarsa", 0.25, 0.99, 0.05, 0),
                ("sarsa", 0.30, 0.985, 0.05, 0),
                ("sarsa", 0.20, 0.995, 0.03, 0),
                ("q_learning", 0.20, 0.995, 0.03, 0),
            )
        for interval in intervals:
            for index, (algorithm, alpha, gamma, epsilon_min, initial_q) in enumerate(learners, 1):
                config = dict(environment=environment, episodes=self.episodes, algorithm=algorithm,
                              battery_protocol=protocol, charge_bucket=interval, alpha=alpha, gamma=gamma,
                              epsilon_min=epsilon_min, initial_q=initial_q, reward_weights=reward)
                rows = self.trials(config, "development", f"charge_band_{interval}_settings_{index}",
                                   panel="charging-development" if self.expanded else None)
                candidates.append((config, rows))
                print(f"{self.phase}: {algorithm} charge band {interval}, "
                      f"{sum(row['passed'] for row in rows)}/{len(rows)} development passes", flush=True)
        selected, development = max(candidates, key=lambda candidate: rank(candidate[1]))
        exact = {**selected, "charge_bucket": 0}
        comparisons = (
            ("default", dict(environment=environment, episodes=self.episodes, algorithm=selected["algorithm"],
                             reward_weights=defaults)),
            ("reward_only", dict(environment=environment, episodes=self.episodes, algorithm=selected["algorithm"],
                                 reward_weights=reward)),
            ("full_exact", {**exact, "battery_protocol": "full"}),
            ("mixed_exact", exact),
            ("selected", selected),
        )
        results = {}
        for stage, config in comparisons:
            rows = self.trials(config, "confirmation", stage, panel="charging-validation" if self.expanded else None)
            results[stage] = dict(passes=sum(row["passed"] for row in rows), trials=len(rows),
                                  configuration=digest(config), mean_ticks=mean(row["cost_ticks"] for row in rows),
                                  mean_energy=mean(row["energy"] for row in rows))
        print(f"{self.phase}: charging diagnostic confirmation {results}", flush=True)
        return dict(selected=selected, development_passes=sum(row["passed"] for row in development), results=results)

    def collect_fulfillment_diagnostic(self, recharge=False, multi_step=False):
        environment = PHASES[self.phase]
        defaults = asdict(run_type_for(environment).reward_weights)
        credits = {"pickup_reward": 35, "queue_reward": 60, "packing_reward": 80, "return_reward": 120,
                   "delivery_reward": 250, "blocked_cost": 8, "failure_cost": 100}
        candidates = []
        for algorithm in ("sarsa",) if recharge or multi_step else ("sarsa", "q_learning"):
            common = dict(environment=environment, episodes=self.episodes, algorithm=algorithm,
                          local_peer_state=True, alpha=0.25, gamma=0.995, epsilon_min=0.04, initial_q=0)
            variants = (
                ("local_default_rewards", common),
                ("local_workflow_credits", {**common, "reward_weights": {**defaults, **credits}}),
                ("higher_exploration", {**common, "epsilon_min": 0.12, "decay_fraction": 0.95,
                                        "reward_weights": {**defaults, **credits}}),
                ("larger_workflow_credits", {**common, "reward_weights": {
                    **defaults, **credits, "queue_reward": 200, "packing_reward": 200, "return_reward": 300,
                }}),
            )
            if self.expanded:
                common = {**common, "individual_rewards": True}
                variants = (
                    ("individual_workflow_credits", {**common, "reward_weights": {**defaults, **credits}}),
                    ("individual_larger_credits", {**common, "reward_weights": {
                        **defaults, **credits, "failure_cost": 250, "return_reward": 250,
                    }}),
                    ("individual_low_exploration", {**common, "epsilon_min": 0.02, "decay_fraction": 0.45,
                                                    "reward_weights": {**defaults, **credits}}),
                )
            if recharge:
                common = {**common, "individual_rewards": True}
                if self.expanded:
                    common = {**common, "varied_shift_charge": True, "epsilon_min": 0.025, "decay_fraction": 0.65}
                variants = tuple((f"charge_credit_{weight}", {**common, "reward_weights": {
                    **defaults, **credits, "time_cost": 1, "energy_cost": max(weight, 2), "charge_reward": weight,
                }}) for weight in ((0, 2, 5, 9) if self.expanded else (2, 5, 9)))
            if multi_step:
                common = {**common, "alpha": 0.16, "individual_rewards": True, "epsilon_min": 0.03,
                          "decay_fraction": 0.7, "reward_weights": {**defaults, **credits}}
                variants = tuple((f"sarsa_{steps}_step", {**common, "sarsa_update_steps": steps})
                                 for steps in (3, 6, 12)) + (
                    ("sarsa_6_step_varied", {**common, "sarsa_update_steps": 6, "varied_shift_charge": True}),
                )
            for name, config in variants:
                rows = self.trials(config, "development", name)
                candidates.append((config, rows))
                print(f"{self.phase}: {algorithm} {name}, {sum(row['passed'] for row in rows)}/{len(rows)} passes, "
                      f"{sum(row['orders_completed'] for row in rows)} orders staged", flush=True)
        selected, development = max(candidates, key=lambda candidate: rank(candidate[1]))
        full_peer = {name: value for name, value in selected.items() if name != "local_peer_state"}
        if multi_step:
            comparison = ("matched_one_step", {**selected, "sarsa_update_steps": 1})
        elif recharge and self.expanded:
            comparison = ("matched_full_start", {name: value for name, value in selected.items() if name != "varied_shift_charge"})
        elif recharge:
            comparison = ("matched_no_charge_credit", {
                **selected, "reward_weights": {**selected["reward_weights"], "charge_reward": 0},
            })
        elif self.expanded:
            comparison = ("matched_team_reward", {name: value for name, value in selected.items() if name != "individual_rewards"})
        else:
            comparison = ("full_peer", full_peer)
        comparisons = (
            ("default", dict(environment=environment, episodes=self.episodes, algorithm=selected["algorithm"])),
            comparison,
            ("selected", selected),
        )
        results = {}
        for stage, config in comparisons:
            rows = self.trials(config, "confirmation", stage)
            results[stage] = dict(passes=sum(row["passed"] for row in rows), trials=len(rows),
                                  configuration=digest(config), orders=sum(row["orders_completed"] for row in rows),
                                  mean_ticks=mean(row["cost_ticks"] for row in rows))
        print(f"{self.phase}: fulfillment diagnostic confirmation {results}", flush=True)
        return dict(selected=selected, development_passes=sum(row["passed"] for row in development), results=results)

    def collect_factored_fulfillment(self, checkpoints=False):
        configs = factored_fulfillment_configs(self.episodes)
        stage = "selected_checkpoint" if checkpoints else "factored"
        if not checkpoints:
            del configs["selected_checkpoint"]
        chosen = configs[stage]
        development = self.trials(chosen, "development", stage, "shift-development" if checkpoints else "development")
        results = {}
        for stage, config in configs.items():
            rows = self.trials(config, "confirmation", stage)
            results[stage] = dict(passes=sum(row["passed"] for row in rows), trials=len(rows),
                                  configuration=digest(config), orders=sum(row["orders_completed"] for row in rows),
                                  mean_ticks=mean(row["cost_ticks"] for row in rows))
        return dict(selected=chosen, development_passes=sum(row["passed"] for row in development),
                    results=results)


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
    parser.add_argument("--seed-offset", type=int, default=0, help="Shift both seed sets for a separate diagnostic round.")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--charging-diagnostic", action="store_true", help="Screen charge observations for V2.")
    diagnostic.add_argument("--fulfillment-diagnostic", action="store_true", help="Screen local peer observations and credits for V7.")
    diagnostic.add_argument("--recharge-diagnostic", action="store_true", help="Screen V7 recharge credits.")
    diagnostic.add_argument("--multi-step-diagnostic", action="store_true", help="Screen V7 SARSA update horizons.")
    diagnostic.add_argument("--factored-sarsa-diagnostic", action="store_true", help="Repeat the V7 factored SARSA comparison.")
    diagnostic.add_argument("--checkpoint-diagnostic", action="store_true", help="Repeat the V7 checkpoint comparison.")
    diagnostic.add_argument("--operations-development", action="store_true", help="Select V3–V6 recipes on development cases.")
    diagnostic.add_argument("--operations-confirmation", type=Path, metavar="DEVELOPMENT_MANIFEST",
                            help="Evaluate frozen V3–V6 recipes from a completed development manifest.")
    args = parser.parse_args()
    if not 25 <= args.episodes <= MAX_EPISODES or not args.output.is_dir() or not re.fullmatch(r"[a-z0-9-]+", args.label):
        parser.error(f"Use 25–{MAX_EPISODES} episodes, an existing output directory, and a lowercase label.")
    offset = 300 if args.expanded else 200 if args.service_rewards else 100 if args.replication else 0
    seeds = {split: tuple(seed + offset for seed in values[:args.seeds]) for split, values in SEEDS.items()}
    if args.charging_diagnostic:
        if args.phase != ["v2"] or not args.replication or args.seeds != 2:
            parser.error("Use --phase v2 --replication --seeds 2 for the charging diagnostic.")
        seeds = ({"development": (6907, 6911), "confirmation": (7901, 7907)} if args.expanded else
                 {"development": (6803, 6811), "confirmation": (7807, 7817)})
    if args.fulfillment_diagnostic or args.recharge_diagnostic or args.multi_step_diagnostic:
        if args.phase != ["v7"] or not args.replication or args.seeds != 2:
            parser.error("Use --phase v7 --replication --seeds 2 for the fulfillment diagnostic.")
        seeds = ({"development": (6923, 6937), "confirmation": (7927, 7933)} if args.expanded else
                 {"development": (6809, 6823), "confirmation": (7831, 7841)})
        if args.recharge_diagnostic:
            seeds = {"development": (7069, 7079), "confirmation": (8069, 8081)}
        if args.multi_step_diagnostic:
            seeds = {"development": (7297, 7307), "confirmation": (8309, 8311)}
    if args.factored_sarsa_diagnostic or args.checkpoint_diagnostic:
        if args.phase != ["v7"] or not args.replication:
            parser.error("Use --phase v7 --replication for the factored SARSA diagnostic.")
        seeds = CHECKPOINT_SEEDS if args.checkpoint_diagnostic else FACTORED_SEEDS
    locked = None
    if args.operations_development or args.operations_confirmation:
        if any(phase not in OPERATIONS_PHASES for phase in args.phase):
            parser.error("The operations study supports V3–V6.")
        seeds = {split: values[:args.seeds] for split, values in OPERATIONS_SEEDS.items()}
        if args.operations_confirmation:
            locked = json.loads(args.operations_confirmation.read_text(encoding="utf-8"))
            if (locked.get("status") != "complete" or not locked.get("operations_development")
                    or locked.get("engine") != simulator_provenance() or locked.get("episodes") != args.episodes
                    or any(phase not in locked.get("phases", {}) for phase in args.phase)):
                parser.error("Use a completed operations manifest from this simulator and entry budget.")
    seeds = {split: tuple(seed + args.seed_offset for seed in values) for split, values in seeds.items()}
    if any(not 0 <= seed < 2**32 for values in seeds.values() for seed in values):
        parser.error("The seed offset produces an invalid training seed.")
    if locked and set(seeds["confirmation"]) & set(locked["seeds"]["development"]):
        parser.error("Confirmation training seeds must differ from the development seeds.")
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
        "charging_diagnostic": args.charging_diagnostic,
        "fulfillment_diagnostic": args.fulfillment_diagnostic,
        "recharge_diagnostic": args.recharge_diagnostic,
        "multi_step_diagnostic": args.multi_step_diagnostic,
        "factored_sarsa_diagnostic": args.factored_sarsa_diagnostic,
        "checkpoint_diagnostic": args.checkpoint_diagnostic,
        "operations_development": args.operations_development,
        "operations_confirmation_of": (
            sha256(args.operations_confirmation.read_bytes()).hexdigest() if locked else None
        ),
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
                study = Study(
                    phase, writers, seeds, args.episodes, args.replication, args.service_rewards, args.expanded,
                )
                if args.charging_diagnostic:
                    result = study.collect_charging_diagnostic()
                elif args.fulfillment_diagnostic:
                    result = study.collect_fulfillment_diagnostic()
                elif args.recharge_diagnostic:
                    result = study.collect_fulfillment_diagnostic(recharge=True)
                elif args.multi_step_diagnostic:
                    result = study.collect_fulfillment_diagnostic(multi_step=True)
                elif args.factored_sarsa_diagnostic:
                    result = study.collect_factored_fulfillment()
                elif args.checkpoint_diagnostic:
                    result = study.collect_factored_fulfillment(checkpoints=True)
                elif args.operations_development:
                    result = study.collect_operations_development()
                elif locked:
                    result = study.collect_operations_confirmation(locked["phases"][phase]["frozen_configurations"])
                else:
                    result = study.collect()
                manifest["phases"][phase] = result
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
