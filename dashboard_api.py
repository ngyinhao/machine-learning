from base64 import b64decode, b64encode
from collections import OrderedDict
from dataclasses import asdict, replace
from gzip import GzipFile, compress
from io import BytesIO
from itertools import product
import json
from uuid import uuid4

from agents import FleetPPOSettings, PPOSettings, policy_snapshot, restore_policy
from fleet import (
    FLEET_CASES, FLEET_CHARGERS, FLEET_Q_LEARNING_DEFAULTS, FLEET_STANDARD_CASES, FLEET_TRAINING_PROTOCOLS,
    FleetRun, fleet_reference,
)
from fulfillment import (
    CASES as SHIFT_CASES, CELLS as SHIFT_CELLS, QUEUE_BAYS, SARSA_MAX_UPDATE_STEPS, SHIFT_TICKS,
    FulfillmentRun, FulfillmentSandbox, fulfillment_reference,
)
from study_evaluation import evaluate_study_policy
from warehouse import (
    AGENTS, BATTERY_CAPACITY, BATTERY_PROTOCOLS, BATTERY_STARTS, CHARGER, CHARGE_BUCKET_MAX, DOCK, ENERGY_SCALE, EXPLORATION_DEFAULTS,
    FLOOR_PLANS, HELD_OUT_LAYOUT, HORIZON, LAYOUT, LAYOUT_BATTERY_PROTOCOLS, PACKING_STATION, PICK_BAYS, REPLENISHMENT_ROUTE,
    REPLENISHMENT_STEP, START, TABULAR_DEFAULTS, TRANSFER_FLOOR, TRANSFER_LAYOUT, TrainingRun,
    demo_route, generated_layouts, offset_training_layouts, shared_aisle_previews,
)


HYPERPARAMETER_FIELDS = {
    "alpha": ("Learning rate (α)", 0, 1, "How strongly each update changes an action value."),
    "gamma": ("Discount factor (γ)", 0, 1, "How much future rewards count."),
    "epsilon_min": ("Minimum exploration (ε)", 0, 1, "The lowest probability of choosing a random action."),
    "decay_fraction": ("Exploration decay fraction", 0, 1, "Fraction of the run used to reduce exploration from 1 toward 0, stopping at minimum ε."),
    "initial_q": ("Initial Q-value", -1000, 1000, "Starting value for each state–action pair before learning."),
    "actor_learning_rate": ("Actor learning rate", 0, 0.05, "Step size for updating action preferences."),
    "critic_learning_rate": ("Critic learning rate", 0, 0.1, "Step size for updating value estimates."),
    "gae_lambda": ("Advantage smoothing (λ)", 0, 1, "How much advantage estimates carry forward information from later steps."),
    "clip_ratio": ("PPO clipping (±)", 0, 0.5, "Allowed change in the probability ratio before clipping applies."),
    "epochs": ("Passes per update", 1, 10, "Number of passes over the collected episodes."),
    "rollout_episodes": ("Episodes per update", 1, 50, "Number of episodes collected before updating the policy."),
}
INTEGER_HYPERPARAMETERS = ("epochs", "rollout_episodes")
FLEET_PPO_DEFAULTS = asdict(FleetPPOSettings())
MIN_REWARD_WEIGHT = 0
MAX_REWARD_WEIGHT = 1000
MAX_EPISODES = 24000


def training_hyperparameters():
    fields = {
        algorithm: [
            {"name": name, "label": label, "description": description, "min": lower, "max": upper,
             "default": defaults[name], **({"step": 1} if name in INTEGER_HYPERPARAMETERS else {})}
            for name, (label, lower, upper, description) in HYPERPARAMETER_FIELDS.items()
            if name in defaults
        ]
        for algorithm, defaults in {
            **TABULAR_DEFAULTS, "dqn": EXPLORATION_DEFAULTS, "ppo": asdict(PPOSettings()), "fleet:ppo": FLEET_PPO_DEFAULTS,
        }.items()
    }
    for field in fields["ppo"]:
        if field["name"] in ("actor_learning_rate", "critic_learning_rate"):
            field["max"] = 1
    for field in fields["q_learning"]:
        fleet_default = FLEET_Q_LEARNING_DEFAULTS[field["name"]]
        if fleet_default != field["default"]:
            field["fleet_default"] = fleet_default
    return fields


def warehouse_payload():
    return {
        "layout": LAYOUT, "start": START, "dock": DOCK,
        "reward_settings": {
            "min": MIN_REWARD_WEIGHT, "max": MAX_REWARD_WEIGHT,
            "defaults": {
                environment: asdict(run_type_for(environment).reward_weights)
                for environment in (*TrainingRun.environments, FleetRun.environment, FulfillmentRun.environment)
            },
        },
        "navigation_demo": demo_route(),
        "pick_bays": PICK_BAYS, "stocked_racks_demo": demo_route(order="CARTON"),
        "charger": CHARGER, "battery_capacity": BATTERY_CAPACITY / ENERGY_SCALE,
        "battery_starts": {case: charge / ENERGY_SCALE for case, charge in BATTERY_STARTS.items()},
        "charge_bucket_max": CHARGE_BUCKET_MAX,
        "max_episodes": MAX_EPISODES,
        "sarsa_max_update_steps": SARSA_MAX_UPDATE_STEPS,
        "charging_demos": {case: demo_route(order="CARTON", battery_case=case) for case in BATTERY_STARTS},
        "packing_station": PACKING_STATION,
        "packing_demos": {
            case: demo_route(order="CARTON", battery_case=case, packing=True) for case in BATTERY_STARTS
        },
        "floor_plans": {
            layout: {
                "name": floor.name, "cells": floor.cells, "charger": floor.start, "dock": floor.dock,
                "packing_station": floor.packing_station, "pick_bays": floor.pick_bays,
                "held_out": layout == HELD_OUT_LAYOUT,
                "demos": {
                    case: demo_route(order="CARTON", battery_case=case, packing=True, layout=layout)
                    for case in BATTERY_STARTS
                },
            }
            for layout, floor in FLOOR_PLANS.items()
        },
        "generated_floors": {
            layout: {"name": floor.name, "cells": floor.cells, "charger": floor.start, "dock": floor.dock,
                     "packing_station": floor.packing_station, "pick_bays": floor.pick_bays}
            for layout, (floor, _) in {
                **generated_layouts(), **offset_training_layouts(), TRANSFER_LAYOUT: (TRANSFER_FLOOR, None),
            }.items()
        },
        "shared_aisles": {
            "parking": REPLENISHMENT_ROUTE[0], "replenishment_bay": REPLENISHMENT_ROUTE[REPLENISHMENT_STEP],
            "previews": shared_aisle_previews(),
        },
        "fleet": {
            "chargers": FLEET_CHARGERS, "cases": FLEET_CASES,
            "preview": fleet_reference(*FLEET_STANDARD_CASES[0]),
        },
        "fulfillment": {
            "queue_bays": QUEUE_BAYS, "cases": SHIFT_CASES,
            "floor": {
                "name": "Fulfillment floor", "cells": SHIFT_CELLS, "dock": DOCK, "charger": CHARGER,
                "packing_station": PACKING_STATION, "pick_bays": PICK_BAYS,
            },
            "preview": fulfillment_reference(SHIFT_CASES[2]),
        },
    }


def run_type_for(environment):
    return {FleetRun.environment: FleetRun, FulfillmentRun.environment: FulfillmentRun}.get(environment, TrainingRun)


def resolve_reward_weights(payload, defaults):
    weights = payload.get("reward_weights", {})
    if not isinstance(weights, dict) or weights.keys() - asdict(defaults).keys():
        raise ValueError(f"Use the supported reward weights: {', '.join(asdict(defaults))}.")
    for value in weights.values():
        if type(value) not in (int, float) or not MIN_REWARD_WEIGHT <= value <= MAX_REWARD_WEIGHT:
            raise ValueError(f"Enter reward weights from {MIN_REWARD_WEIGHT:,} to {MAX_REWARD_WEIGHT:,}.")
    return replace(defaults, **weights)


def training_config(payload):
    episodes = payload.get("episodes")
    seed = payload.get("seed")
    algorithm = payload.get("algorithm")
    environment = payload.get("environment", "navigation")
    if not isinstance(environment, str):
        raise ValueError("Choose a supported warehouse environment.")
    if type(episodes) is not int or not 25 <= episodes <= MAX_EPISODES:
        raise ValueError(f"Enter an episode count from 25 to {MAX_EPISODES:,}.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Enter a seed from 0 to 4,294,967,295.")
    if not isinstance(algorithm, str) or algorithm not in AGENTS:
        raise ValueError("Choose a supported algorithm.")
    if payload.get("traffic", "none") != "none":
        raise ValueError("The forklift patrol has been removed. Select an environment to configure AMR traffic.")
    if "profile" in payload or "exposure_cost" in payload:
        raise ValueError("Use the environment's reward weights or pass explicit reward_weights.")
    if payload.get("round_trip", False) is not False:
        raise ValueError("The selected environment has a fixed mission.")
    config = {
        "episodes": episodes, "seed": seed, "algorithm": algorithm,
        "round_trip": False, "environment": environment,
        "reward_weights": resolve_reward_weights(payload, run_type_for(environment).reward_weights),
    }
    if environment in ("navigation", "stocked_racks", "charging_dock") and config["reward_weights"].packing_reward:
        raise ValueError("Packing rewards require a packing environment.")
    if environment == "navigation" and config["reward_weights"].pickup_reward:
        raise ValueError("Pickup rewards require an environment with item pickup.")
    if environment in ("navigation", "stocked_racks") and config["reward_weights"].charge_reward:
        raise ValueError("Recharge rewards require an environment with batteries.")
    if environment in ("navigation", "stocked_racks", FulfillmentRun.environment) and config["reward_weights"].top_up_reward:
        raise ValueError("Episode top-up rewards are available in V2–V6.")
    battery_protocol_environments = {
        "charging_dock", "pack_and_stage", "multiple_layouts", "shared_aisles", FleetRun.environment,
    }
    if environment in battery_protocol_environments:
        battery_protocol = payload.get("battery_protocol", "full")
        protocols = FLEET_TRAINING_PROTOCOLS if environment == FleetRun.environment else BATTERY_PROTOCOLS
        if environment == "multiple_layouts":
            protocols = LAYOUT_BATTERY_PROTOCOLS
        if not isinstance(battery_protocol, str) or battery_protocol not in protocols:
            raise ValueError("Choose a starting-charge protocol supported by this environment.")
        config["battery_protocol"] = battery_protocol
    elif "battery_protocol" in payload:
        raise ValueError("Starting-charge protocols are unavailable in this environment.")
    if "charge_bucket" in payload:
        if environment not in battery_protocol_environments or environment == FleetRun.environment or algorithm == "dqn":
            raise ValueError("Charge bands require a battery-enabled single-robot learner that uses a table.")
        value = payload["charge_bucket"]
        if type(value) is not int or not 0 <= value <= CHARGE_BUCKET_MAX:
            raise ValueError(f"Use a whole number from 0 to {CHARGE_BUCKET_MAX} for battery charge bands.")
        if value:
            config["charge_bucket"] = value
    if environment == "multiple_layouts" or "layout_training" in payload:
        config["layout_training"] = payload.get("layout_training", "original")
    if "compact_observation" in payload:
        value = payload["compact_observation"]
        if type(value) is not bool or environment not in ("multiple_layouts", "shared_aisles", FleetRun.environment):
            raise ValueError("Compact observations are available in V4–V6 as a true or false setting.")
        if value:
            config["compact_observation"] = True
    if "select_fleet_checkpoint" in payload:
        value = payload["select_fleet_checkpoint"]
        if type(value) is not bool or environment != FleetRun.environment:
            raise ValueError("Fleet development checkpoint selection is available in V6.")
        if value:
            config["select_fleet_checkpoint"] = True
    if "select_layout_checkpoint" in payload:
        value = payload["select_layout_checkpoint"]
        if type(value) is not bool or environment != "multiple_layouts":
            raise ValueError("Layout development checkpoint selection is available in V4.")
        if value:
            config["select_layout_checkpoint"] = True
    if "factored_layout_ppo" in payload:
        value = payload["factored_layout_ppo"]
        if type(value) is not bool or environment != "multiple_layouts" or algorithm != "ppo":
            raise ValueError("Factored layout preferences are available in V4 PPO.")
        if value:
            config["factored_layout_ppo"] = True
    for flag in ("local_peer_state", "individual_rewards"):
        if flag in payload:
            value = payload[flag]
            allowed = environment == FulfillmentRun.environment and algorithm in TABULAR_DEFAULTS
            if flag == "individual_rewards":
                allowed |= environment == FleetRun.environment
            if not allowed or type(value) is not bool:
                raise ValueError(f"Use a supported true or false value for {flag}.")
            if value:
                config[flag] = True
    if "varied_shift_charge" in payload:
        value = payload["varied_shift_charge"]
        if environment != FulfillmentRun.environment or type(value) is not bool:
            raise ValueError("Varied shift charges are available in V7 as a true or false setting.")
        if value:
            config["varied_shift_charge"] = True
    if "sarsa_update_steps" in payload:
        value = payload["sarsa_update_steps"]
        if environment != FulfillmentRun.environment or algorithm != "sarsa":
            raise ValueError("SARSA update steps are available in V7 for SARSA.")
        if type(value) is not int or not 1 <= value <= SARSA_MAX_UPDATE_STEPS:
            raise ValueError(f"Use 1 to {SARSA_MAX_UPDATE_STEPS} SARSA update steps.")
        if value != 1:
            config["sarsa_update_steps"] = value
    if "factored_sarsa" in payload:
        value = payload["factored_sarsa"]
        if environment != FulfillmentRun.environment or algorithm != "sarsa" or type(value) is not bool:
            raise ValueError("Factored action values are available in V7 for SARSA as a true or false setting.")
        if value:
            if config.get("sarsa_update_steps", 1) != 1:
                raise ValueError("Factored SARSA uses one-step updates.")
            config["factored_sarsa"] = True
    if "select_v7_checkpoint" in payload:
        value = payload["select_v7_checkpoint"]
        if type(value) is not bool or (value and not config.get("factored_sarsa")):
            raise ValueError("Development checkpoint selection requires factored SARSA.")
        if value:
            config["select_v7_checkpoint"] = True
    fleet = environment in (FleetRun.environment, FulfillmentRun.environment)
    schema_key = "fleet:ppo" if fleet and algorithm == "ppo" else algorithm
    for field in training_hyperparameters().get(schema_key, ()):
        name = field["name"]
        default = field.get("fleet_default", field["default"]) if fleet else field["default"]
        value = payload.get(name, default)
        if type(value) not in (int, float) or not field["min"] <= value <= field["max"]:
            raise ValueError(f'Enter {field["label"].lower()} from {field["min"]} to {field["max"]}.')
        if field.get("step") == 1 and type(value) is not int:
            raise ValueError(f'Enter a whole number for {field["label"].lower()}.')
        config[name] = value
    return config


def evaluation_agents(run):
    if not isinstance(run, FleetRun):
        return (run.agent,)
    return (run.policy,) if run.policy is not None else run.agents


def factory_saved_run(archive):
    if not isinstance(archive, dict):
        raise ValueError("Open a saved training run first.")
    snapshot = archive.get("policy")
    if not isinstance(snapshot, dict) or snapshot.get("version") not in (1, 2):
        raise ValueError("This run has a recorded replay. Save a new run to evaluate its policy live.")
    config = archive.get("config")
    replay = archive.get("replay")
    factory = archive.get("factory")
    history = archive.get("history")
    if not all(isinstance(value, dict) for value in (config, replay, factory)) or not isinstance(history, list):
        raise ValueError("The saved run is missing its evaluation settings.")
    recorded = replay.get("result")
    floor = factory.get("floor")
    if not isinstance(recorded, dict) or not isinstance(floor, dict):
        raise ValueError("The saved run is missing its evaluation scenario.")
    config = training_config(config)
    run = run_type_for(config["environment"])(**config, _legacy_policy=snapshot["version"] == 1)
    run.history = history
    agents = evaluation_agents(run)
    maximum_size = 96 * 1024 * 1024
    try:
        encoded = snapshot.get("weights_gzip")
        if not isinstance(encoded, str):
            raise ValueError("Missing weights.")
        with GzipFile(fileobj=BytesIO(b64decode(encoded, validate=True))) as stream:
            serialized = stream.read(maximum_size + 1)
        if len(serialized) > maximum_size:
            raise ValueError("Weights exceed the size limit.")
        weights = json.loads(serialized)
    except (EOFError, OSError, ValueError) as error:
        raise ValueError("The saved policy weights could not be read.") from error
    if not isinstance(weights, list) or len(weights) != len(agents):
        raise ValueError("This run has an incompatible saved policy.")
    for agent, values in zip(agents, weights):
        restore_policy(agent, values)
    return run, replay, floor


def factory_evaluation(archive, case_index, sample):
    run, replay, floor = factory_saved_run(archive)
    recorded = replay["result"]
    samples = 1
    if isinstance(run, FleetRun):
        cases = run.cases
        default_case = replay.get("fleet_case", 0)
        if type(default_case) is not int or not 0 <= default_case < len(cases):
            default_case = 0
        if isinstance(run, FulfillmentRun):
            names = [f"{workload.title()} arrivals · {item.lower()} first" for workload, item in cases]
        else:
            names = [f"AMR 1 {item.lower()} · {charge} / {other} charge" for item, charge, other in cases]
        if replay.get("policy_mode") == "sampled":
            samples = 4
    else:
        layouts = FLOOR_PLANS if run.multiple_layouts else ("original",)
        cases = list(product(layouts, run.order_choices, run.battery_choices, run.release_choices))
        recorded_case = (recorded.get("layout", "original"), recorded.get("order"),
                         recorded.get("battery_case"), recorded.get("release_tick"))
        default_case = cases.index(recorded_case) if recorded_case in cases else 0
        names = []
        for layout, order, battery, release in cases:
            description = [FLOOR_PLANS[layout].name] if run.multiple_layouts else []
            if order:
                description.append(f"{order.title()} order")
            if battery:
                description.append(f"{battery} charge")
            if release is not None:
                description.append(f"replenishment at tick {release}")
            names.append(" · ".join(description) or "Navigation")

    case_index = default_case if case_index is None else case_index
    if type(case_index) is not int or not 0 <= case_index < len(cases):
        raise ValueError("Choose an available evaluation scenario.")
    if type(sample) is not int or not 0 <= sample < samples:
        raise ValueError("Choose an available evaluation sample.")
    case = cases[case_index]
    if isinstance(run, FleetRun):
        steps = run.evaluation_steps(case, sample=sample if samples > 1 else None)
    else:
        layout, order, battery, release = case
        steps = run.evaluation_steps(order=order, battery_case=battery, layout=layout, release_tick=release)
        if run.multiple_layouts:
            plan = FLOOR_PLANS[layout]
            floor = {"cells": plan.cells, "charger": plan.start, "dock": plan.dock,
                     "packing_station": plan.packing_station, "pick_bays": plan.pick_bays}
    return steps, {
        "floor": floor, "scenarios": names, "scenario": case_index, "samples": samples, "sample": sample,
        "horizon": SHIFT_TICKS if isinstance(run, FulfillmentRun) else HORIZON,
    }


def factory_sandbox(archive):
    run = None
    if archive is not None:
        run, _, _ = factory_saved_run(archive)
        if not isinstance(run, FulfillmentRun):
            raise ValueError("Choose a saved V7 policy for the Live Sandbox.")
    sandbox = FulfillmentSandbox(run)
    return sandbox, {
        "floor": {
            "name": "Fulfillment floor", "cells": SHIFT_CELLS, "dock": DOCK, "charger": CHARGER,
            "packing_station": PACKING_STATION, "pick_bays": PICK_BAYS,
        },
        "items": list(PICK_BAYS),
        "parcel_limit": sandbox.parcel_limit,
    }


class DashboardSession:
    def __init__(self):
        self.run = None
        self.run_id = None
        self.run_config = None
        self.last_batch = None
        self.factory_sessions = OrderedDict()

    def dispatch(self, action, payload):
        if action == "factory-start":
            if payload.get("sandbox") is True:
                steps, result = factory_sandbox(payload.get("archive"))
                frame = steps.frame()
            else:
                steps, result = factory_evaluation(
                    payload.get("archive"), payload.get("scenario"), payload.get("sample", 0),
                )
                frame = next(steps)
            evaluation_id = uuid4().hex
            self.factory_sessions[evaluation_id] = (steps, frame, None)
            if len(self.factory_sessions) > 16:
                self.factory_sessions.popitem(last=False)
            return {**result, "evaluation_id": evaluation_id, "frame": frame}
        if action == "factory-step":
            evaluation_id = payload.get("evaluation_id")
            if not isinstance(evaluation_id, str) or evaluation_id not in self.factory_sessions:
                raise ValueError("This evaluation has expired. Restart it to continue.")
            steps, frame, result = self.factory_sessions[evaluation_id]
            cursor = payload.get("cursor")
            if type(cursor) is not int or cursor not in (frame["tick"], frame["tick"] - 1):
                raise ValueError("The evaluation is out of sync. Restart it to continue.")
            if result is None and cursor == frame["tick"]:
                if isinstance(steps, FulfillmentSandbox):
                    frame = steps.step(payload.get("parcels", []))
                else:
                    frame = next(steps)
                if frame["outcome"] != "running":
                    try:
                        next(steps)
                    except StopIteration as completed:
                        result = completed.value
                self.factory_sessions[evaluation_id] = (steps if result is None else None, frame, result)
            self.factory_sessions.move_to_end(evaluation_id)
            return {"frame": frame, "result": result}
        if action == "start":
            config = training_config(payload)
            run_type = run_type_for(config["environment"])
            self.run = run_type(**config)
            config["reward_weights"] = asdict(self.run.reward_weights)
            config["training_protocol"] = "scratch"
            if config["environment"] in ("charging_dock", "pack_and_stage", "multiple_layouts", "shared_aisles",
                                         FleetRun.environment, FulfillmentRun.environment):
                config["battery_capacity"] = BATTERY_CAPACITY / ENERGY_SCALE
            self.run_id = uuid4().hex
            self.run_config = config
            self.last_batch = None
            return {"run_id": self.run_id, "config": config}
        if self.run is None or payload.get("run_id") != self.run_id:
            raise LookupError("Unknown run")
        if action == "checkpoint":
            if len(self.run.history) != self.run.total:
                raise ValueError("Finish training before saving a runnable policy.")
            weights = [policy_snapshot(agent) for agent in evaluation_agents(self.run)]
            serialized = json.dumps(weights, separators=(",", ":"), allow_nan=False).encode("utf-8")
            return {"version": 2, "weights_gzip": b64encode(compress(serialized, compresslevel=3)).decode("ascii")}
        if action == "advance":
            cursor = payload.get("cursor")
            if self.last_batch is not None and cursor == self.last_batch[0]:
                return self.last_batch[1]
            if type(cursor) is not int or cursor != len(self.run.history):
                raise ValueError("Training progress is out of sync. Start a new run.")
            result = self.run.advance(10)
            self.last_batch = (cursor, result)
            return result
        if action == "study-evaluate":
            if len(self.run.history) != self.run.total:
                raise ValueError("Complete training before running the study evaluation.")
            return evaluate_study_policy(self.run_config["environment"], self.run, self.run_config["seed"],
                                         payload.get("panel"))
        if action == "evaluate":
            if not isinstance(self.run, FleetRun) or len(self.run.history) != self.run.total:
                raise ValueError("Complete fleet training before evaluating a tuning run.")
            return {
                "trials": self.run.evaluate(sampled=True),
                "training_ticks": sum(episode["steps"] for episode in self.run.history),
            }
        if action == "replay":
            if isinstance(self.run, FleetRun):
                mode = payload.get("policy_mode", "sampled")
                case_index = payload.get("fleet_case", 0)
                cases = self.run.cases
                if mode not in ("sampled", "greedy") or type(case_index) is not int or not 0 <= case_index < len(cases):
                    raise ValueError("Choose a supported fleet replay scenario and policy mode.")
                case = cases[case_index]
                sampled = mode == "sampled"
                reference = (fulfillment_reference(case, weights=self.run.reward_weights)
                             if isinstance(self.run, FulfillmentRun)
                             else fleet_reference(*case, weights=self.run.reward_weights))
                return {
                    **self.run.replay(case, sample=0 if sampled else None),
                    "evaluation": self.run.evaluate(sampled=sampled),
                    "reference": reference,
                }
            layout = payload.get("layout", "original")
            replay = self.run.replay(layout=layout)
            result = replay["result"]
            reference = self.run.reference(result.get("order"), result.get("battery_case"),
                                           layout=layout, release_tick=result.get("release_tick"))
            return {
                **replay, "evaluation": self.run.evaluate(layout), "reference": reference,
                "seen_in_training": any(row.get("layout", "original") == layout for row in self.run.history),
            }
        raise ValueError("Action not found.")
