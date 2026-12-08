from copy import copy
from dataclasses import dataclass, replace
from functools import cache
from heapq import heappop, heappush
from itertools import count, product
from random import Random

from agents import DQN, FLEET_ACTION_PRIOR, FleetPPO, FleetPPOSettings, collect_episode, exploration_rate
from warehouse import (
    ACTIONS, AGENTS, BATTERY_CAPACITY, BATTERY_STARTS, CHARGE_RATE, ENERGY_SCALE, EXPLORATION_DEFAULTS, GAMMA, HORIZON,
    FAILURE_OUTCOMES, MOVE_ENERGY, OPERATIONS_CHECKPOINT_INTERVAL, ORIGINAL_LAYOUT, PICK_BAYS, REPLENISHMENT_ROUTE,
    REWARD_TERMS, START,
    TABULAR_DEFAULTS, VALID_ACTIONS, VARIED_START_CHARGES, WAIT, RewardWeights, Warehouse, distances_to, move_target,
    nearby_offset, resolve_aisle_moves, score,
)


FLEET_PPO_ALGORITHMS = ("ippo", "mappo")
FLEET_Q_LEARNING_DEFAULTS = {**TABULAR_DEFAULTS["q_learning"], "alpha": 0.25, "gamma": GAMMA, "initial_q": 0.0}
FLEET_CHARGERS = (START, REPLENISHMENT_ROUTE[0])
FLEET_CASES = tuple(product(PICK_BAYS, BATTERY_STARTS, BATTERY_STARTS))
FLEET_STANDARD_CASES = tuple((order, "full", "full") for order in PICK_BAYS)
FLEET_LOW_CHARGE_CASES = tuple((order, "low", "low") for order in PICK_BAYS)
FLEET_TRAINING_PROTOCOLS = {"full": FLEET_STANDARD_CASES, "low": FLEET_LOW_CHARGE_CASES, "varied": FLEET_CASES}
FLEET_REWARD_WEIGHTS = RewardWeights(delivery_reward=50.0)


def available_actions(robot):
    return VALID_ACTIONS[robot.position] if robot.outcome == "running" else (WAIT,)


@dataclass(frozen=True)
class FleetObservation:
    actions: tuple
    action_features: tuple
    value_features: tuple
    remaining_steps: int
    key: tuple = ()
    guided: bool = True

    @property
    def action_prior(self):
        if not self.guided:
            return None
        scores = [0.0] * len(ACTIONS)
        for action, features in zip(self.actions, self.action_features):
            scores[action] = sum(weight * value for weight, value in zip(FLEET_ACTION_PRIOR, features))
        return scores

    @property
    def guide(self):
        prior = self.action_prior
        return None if prior is None else max(self.actions, key=prior.__getitem__)

    @property
    def features(self):
        if not self.guided:
            return (*self.value_features, *(float(action in self.actions) for action in range(len(ACTIONS))))
        by_action = {action: (1.0, *features) for action, features in zip(self.actions, self.action_features)}
        unavailable = (0.0,) * 8
        column, row = self.key[0]
        return (*self.value_features, column / 9, row / 9) + tuple(
            value for action in range(len(ACTIONS)) for value in by_action.get(action, unavailable)
        )


def policy_observation(actions, *, position, peer, target, home, charge, carrying, packed, remaining, key, active,
                       tabular=False):
    if tabular:
        return FleetObservation(actions, ((),) if active else (), (), 0, key, guided=False)
    values = (
        1.0, *(coordinate / 9 for coordinate in (*position, *peer, *target, *home)),
        charge / BATTERY_CAPACITY, float(carrying), float(packed), remaining,
    )
    features = tuple(
        tuple(feature * float(option == action) for option in range(len(ACTIONS)) for feature in values)
        for action in actions
    ) if active else ()
    return FleetObservation(actions, features, values, 0, key, guided=False)


class FleetWarehouse:
    def __init__(self, first_order, first_charge, second_charge):
        if (first_order, first_charge, second_charge) not in FLEET_CASES:
            raise ValueError("Choose a supported fleet scenario.")
        second_order = next(item for item in PICK_BAYS if item != first_order)
        self.robots = tuple(
            self._robot(home, order, charge)
            for home, order, charge in zip(FLEET_CHARGERS, (first_order, second_order), (first_charge, second_charge))
        )
        self.tick = 0
        self.outcome = "running"
        self.denials = (0, 0)
        self.waits = (0, 0)
        self.stall_ticks = 0
        self.conflict = None
        self.denied = (False, False)

    @staticmethod
    def _robot(home, order, charge):
        robot = Warehouse(order=order, battery_case=charge, packing=True)
        robot.position = home
        robot.floor = replace(robot.floor, start=home)
        return robot

    def copy(self):
        successor = copy(self)
        successor.robots = tuple(copy(robot) for robot in self.robots)
        return successor

    def key(self):
        return tuple(
            None if robot.outcome == "delivered" else (robot.position, robot.cargo is not None,
                                                        robot.pack_tick is not None, robot.charge)
            for robot in self.robots
        )

    def observe(self):
        observations = []
        for robot, peer in (self.robots, self.robots[::-1]):
            if robot.outcome != "running":
                observations.append(FleetObservation((WAIT,), (), (1.0, 0, 0, 0, 0, 0, 0, 0), 0))
                continue
            base = robot.layout_observation()
            peer_present = peer.outcome == "running"
            distances = distances_to(ORIGINAL_LAYOUT, peer.position) if peer_present else {}
            near = distances.get(robot.position, 5) <= 2
            features = []
            for action in base.actions:
                target = move_target(robot.position, action)
                progress = base.features[action]
                occupied = peer_present and target == peer.position
                features.append((
                    progress, float(action == WAIT), float(occupied), float(near and action == WAIT),
                    float(near) * progress, float(near and distances.get(target, 5) == 1),
                    float(action == WAIT and base.guide == WAIT),
                ))
            value_features = (
                1.0, 1.0, base.remaining_steps / 25, robot.charge / robot.battery_capacity,
                float(robot.cargo is not None), float(robot.pack_tick is not None),
                (HORIZON - self.tick) / HORIZON, float(near),
            )
            key = (
                robot.position, robot.order, robot.cargo is not None, robot.pack_tick is not None,
                robot.charge // (5 * ENERGY_SCALE), peer.position if near else None, base.actions, base.guide,
            )
            observations.append(FleetObservation(base.actions, tuple(features), value_features, base.remaining_steps, key))
        return tuple(observations)

    def policy_observations(self, *, compact=False, tabular=False):
        observations = []
        for robot, peer in (self.robots, self.robots[::-1]):
            target = robot.floor.pick_bays[robot.order][1] if robot.cargo is None else (
                robot.floor.packing_station if robot.pack_tick is None else robot.floor.dock
            )
            peer_position = peer.position
            observed_peer = peer_position
            if compact:
                observed_peer = nearby_offset(robot.position, peer_position) if peer.outcome == "running" else None
                peer_position = observed_peer or (0, 0)
            observations.append(policy_observation(
                available_actions(robot), position=robot.position, peer=peer_position, target=target,
                home=robot.floor.start, charge=robot.charge, carrying=robot.cargo is not None,
                packed=robot.pack_tick is not None, remaining=(HORIZON - self.tick) / HORIZON,
                key=(robot.position, observed_peer, target, robot.charge // (5 * ENERGY_SCALE)),
                active=robot.outcome == "running", tabular=tabular,
            ))
        return tuple(observations)

    def step(self, actions, observations=None):
        if self.outcome != "running":
            raise RuntimeError("Start another fleet episode after termination.")
        allowed = tuple(available_actions(robot) for robot in self.robots) if observations is None else tuple(
            observation.actions for observation in observations
        )
        if len(actions) != 2 or any(type(action) is not int or action not in options
                                    for action, options in zip(actions, allowed)):
            raise ValueError("Choose one legal action per robot.")
        active = tuple(robot.outcome == "running" for robot in self.robots)
        positions = tuple(robot.position for robot in self.robots)
        self.conflict = None
        self.denied = (False, False)
        if all(active):
            targets = tuple(move_target(robot.position, action) if robot.charge >= MOVE_ENERGY else robot.position
                            for robot, action in zip(self.robots, actions))
            decision = resolve_aisle_moves(*positions, *targets)
            self.conflict = decision.conflict
            self.denied = (decision.primary_denied, decision.scripted_denied)
        events = tuple(robot._step(action, denied=denied) if running else None
                       for robot, action, denied, running in zip(self.robots, actions, self.denied, active))
        self.tick += 1
        self.denials = tuple(total + denied for total, denied in zip(self.denials, self.denied))
        self.waits = tuple(total + (running and robot.position == before)
                           for total, running, robot, before in zip(self.waits, active, self.robots, positions))
        self.stall_ticks += bool(self.conflict and positions == tuple(robot.position for robot in self.robots))
        outcomes = tuple(robot.outcome for robot in self.robots)
        if outcomes == ("delivered", "delivered"):
            self.outcome = "delivered"
        elif "depleted" in outcomes:
            self.outcome = "depleted"
        elif self.tick == HORIZON:
            self.outcome = "timeout"
        return events

    def frame(self, events=(None, None), rewards=None):
        frames = [robot.frame(event) for robot, event in zip(self.robots, events)]
        for index, (robot, frame) in enumerate(zip(self.robots, frames)):
            frame["present"] = robot.delivery_tick is None or robot.delivery_tick == self.tick
            frame["denied"] = self.denied[index]
            frame["denials"] = self.denials[index]
            frame["waits"] = self.waits[index]
        stock = {robot.order: int(robot.pickup_tick is None) for robot in self.robots}
        return {
            "layout": ORIGINAL_LAYOUT, "robot": frames[0]["robot"], "second_robot": frames[1]["robot"],
            "tick": self.tick, "fleet": frames, "outcome": self.outcome, "stock": stock,
            "conflict": self.conflict, "stall_ticks": self.stall_ticks, "rewards": rewards or {},
        }

    def summary(self):
        first, second = self.robots
        return {
            "outcome": self.outcome, "steps": self.tick, "blocked": 0, "waits": sum(self.waits),
            "orders_completed": sum(robot.outcome == "delivered" for robot in self.robots),
            "order": first.order, "second_order": second.order,
            "battery_case": first.battery_case, "second_battery_case": second.battery_case,
            "pickup_tick": first.pickup_tick, "second_pickup_tick": second.pickup_tick,
            "pack_tick": first.pack_tick, "second_pack_tick": second.pack_tick,
            "delivery_tick": first.delivery_tick, "second_delivery_tick": second.delivery_tick,
            "first_denials": self.denials[0], "second_denials": self.denials[1],
            "first_waits": self.waits[0], "second_waits": self.waits[1], "stall_ticks": self.stall_ticks,
        }


def fleet_rewards(events, outcome, weights=FLEET_REWARD_WEIGHTS):
    terms = dict.fromkeys(REWARD_TERMS, 0.0)
    for event in events:
        if event is not None:
            for term, value in score(event, weights).items():
                terms[term] += value
    terms["Failure"] = -weights.failure_cost if outcome in FAILURE_OUTCOMES else 0.0
    return terms


@cache
def fleet_route(first_order, first_charge, second_charge):
    def bound(state):
        return max(item.remaining_steps for item in state.observe())

    initial = FleetWarehouse(first_order, first_charge, second_charge)
    sequence = count()
    queue = [(bound(initial), 0, next(sequence), initial, ())]
    visited = {initial.key(): 0}
    while queue:
        _, _, _, warehouse, route = heappop(queue)
        if warehouse.outcome == "delivered":
            return route
        if visited[warehouse.key()] != warehouse.tick:
            continue
        for actions in product(*(available_actions(robot) for robot in warehouse.robots)):
            successor = warehouse.copy()
            successor.step(actions)
            if successor.outcome not in ("running", "delivered"):
                continue
            key = successor.key()
            if successor.tick >= visited.get(key, HORIZON + 1):
                continue
            visited[key] = successor.tick
            priority = successor.tick + bound(successor)
            heappush(queue, (priority, -successor.tick, next(sequence), successor, (*route, actions)))
    raise ValueError("No joint route completes both orders.")


def fleet_reference(first_order, first_charge, second_charge, *, weights=FLEET_REWARD_WEIGHTS):
    warehouse = FleetWarehouse(first_order, first_charge, second_charge)
    frames = [warehouse.frame()]
    for actions in fleet_route(first_order, first_charge, second_charge):
        events = warehouse.step(actions)
        frames.append(warehouse.frame(events, fleet_rewards(events, warehouse.outcome, weights)))
    return frames


class FleetRun:
    def __init__(self, *, episodes, seed, algorithm, environment,
                 round_trip=False, warm_start=False, layout_training="original",
                 alpha=None, gamma=None, epsilon_min=None, decay_fraction=None, initial_q=None,
                 battery_protocol="full", reward_weights=None, compact_observation=False, individual_rewards=False,
                 select_fleet_checkpoint=False, _legacy_policy=False,
                 **ppo_settings):
        if (environment, round_trip, warm_start, layout_training) != (self.environment, False, False, "original"):
            raise ValueError("Fleet training uses the original floor and starts from scratch.")
        if not isinstance(algorithm, str) or (algorithm not in AGENTS and algorithm not in FLEET_PPO_ALGORITHMS):
            raise ValueError("Choose a supported fleet algorithm.")
        if self.environment == "two_learning_robots":
            if not isinstance(battery_protocol, str) or battery_protocol not in FLEET_TRAINING_PROTOCOLS:
                raise ValueError("Choose a supported starting-charge protocol.")
            self.cases = FLEET_TRAINING_PROTOCOLS[battery_protocol]
        elif battery_protocol != "full":
            raise ValueError("Low-charge trials are unavailable during continuous fulfillment.")
        if type(compact_observation) is not bool or (compact_observation and self.environment != FleetRun.environment):
            raise ValueError("Compact observations are available in Two learning robots.")
        if type(individual_rewards) is not bool or (individual_rewards and self.environment != FleetRun.environment):
            raise ValueError("Individual rewards are available in Two learning robots.")
        if type(select_fleet_checkpoint) is not bool or (select_fleet_checkpoint and self.environment != FleetRun.environment):
            raise ValueError("Fleet development checkpoint selection is available in Two learning robots.")
        self.select_fleet_checkpoint = select_fleet_checkpoint
        self.operations_checkpoint = None
        if self.environment == FleetRun.environment:
            self.individual_rewards = individual_rewards
            self.selected_episode = None
        self.compact_observation = compact_observation
        self.varied_charge = battery_protocol == "varied"
        self.batteries = Random(seed ^ 0xBA77)
        self.total = episodes
        self.seed = seed
        if reward_weights is not None:
            self.reward_weights = reward_weights
        self.algorithm = algorithm
        self.legacy_policy = _legacy_policy
        self.random = Random(seed)
        self.scenarios = Random(seed ^ 0xF1EE7)
        self.policy = None
        self.agents = ()
        if algorithm in (*FLEET_PPO_ALGORITHMS, "ppo"):
            if gamma is not None:
                ppo_settings["gamma"] = gamma
            sample = self._observations(self.warehouse_type(*self.cases[0]))[0]
            self.policy = FleetPPO(centralized=algorithm == "mappo", settings=FleetPPOSettings(**ppo_settings),
                                   actor_features=len(sample.action_features[0]), value_features=len(sample.value_features))
        else:
            defaults = FLEET_Q_LEARNING_DEFAULTS if algorithm == "q_learning" else TABULAR_DEFAULTS.get(
                algorithm, EXPLORATION_DEFAULTS,
            )
            self.epsilon_min = defaults["epsilon_min"] if epsilon_min is None else epsilon_min
            self.decay_fraction = defaults["decay_fraction"] if decay_fraction is None else decay_fraction
            self.agents = tuple(
                self._create_agent(seed + index, defaults, alpha, gamma, initial_q)
                for index in range(len(FLEET_CHARGERS))
            )
        self.history = []
        self.rollout = []

    environment = "two_learning_robots"
    cases = FLEET_STANDARD_CASES
    warehouse_type = FleetWarehouse
    reward_weights = FLEET_REWARD_WEIGHTS
    rewards = staticmethod(fleet_rewards)
    reward_terms = REWARD_TERMS

    @staticmethod
    def energy_spent(events):
        return sum(event.energy for event in events if event is not None)

    def _create_agent(self, seed, defaults, alpha, gamma, initial_q):
        if self.algorithm in TABULAR_DEFAULTS:
            return AGENTS[self.algorithm](
                len(ACTIONS), defaults["gamma"] if gamma is None else gamma, self.algorithm == "sarsa",
                defaults["alpha"] if alpha is None else alpha,
                defaults["initial_q"] if initial_q is None else initial_q, None,
            )
        if self.algorithm == "dqn":
            sample = self._observations(self.warehouse_type(*self.cases[0]))[0]
            return DQN(0, 0, HORIZON, len(ACTIONS), GAMMA, seed, feature_count=len(sample.features))
        return AGENTS[self.algorithm](seed, False)

    def _observations(self, warehouse):
        if self.legacy_policy:
            return warehouse.observe()
        if self.environment != FleetRun.environment:
            return warehouse.policy_observations()
        return warehouse.policy_observations(compact=self.compact_observation, tabular=self.algorithm in TABULAR_DEFAULTS)

    def _episode(self, case, *, learn, trace, random_source=None, charge_overrides=None):
        return collect_episode(self._episode_steps(case, learn=learn, trace=trace, random_source=random_source,
                                                   charge_overrides=charge_overrides), trace)

    def _warehouse_for_episode(self, case, learn):
        return self.warehouse_type(*case)

    def _episode_steps(self, case, *, learn, trace, random_source=None, charge_overrides=None):
        if learn and self.legacy_policy:
            raise ValueError("Archived policies are available for evaluation only.")
        warehouse = self._warehouse_for_episode(case, learn)
        if learn and self.varied_charge:
            charge_overrides = tuple(self.batteries.choice(VARIED_START_CHARGES[category]) for category in case[1:])
        if charge_overrides is not None:
            for robot, charge in zip(warehouse.robots, charge_overrides):
                robot.charge = robot.initial_charge = charge * ENERGY_SCALE
        if trace:
            yield warehouse.frame()
        totals = dict.fromkeys(self.reward_terms, 0.0)
        trajectory = []
        energy = 0.0
        episode = len(self.history) + int(learn)
        epsilon = None
        if learn and self.agents and self.agents[0].uses_epsilon:
            epsilon = exploration_rate(episode, self.total, self.epsilon_min, self.decay_fraction)
        sampled = learn or random_source is not None
        action_random = self.random if learn else random_source or Random(self.seed ^ 0x5EED)
        for agent in self.agents:
            agent.start_episode(episode, learn)
        observations = self._observations(warehouse)
        actions = self._select_actions(observations, epsilon, action_random, sampled) if self.agents else None
        while warehouse.outcome == "running":
            if self.policy is not None:
                actions, old_probabilities = self.policy.select(observations, self.random if learn else random_source)
            events = self._step(warehouse, actions, observations)
            rewards = self.rewards(events, warehouse.outcome, self.reward_weights)
            energy += self.energy_spent(events)
            for term, value in rewards.items():
                totals[term] += value
            if trace:
                yield warehouse.frame(events, rewards)
            next_observations = self._observations(warehouse) if warehouse.outcome == "running" else None
            next_actions = None
            if self.algorithm == "sarsa" and next_observations is not None:
                next_actions = self._select_actions(next_observations, epsilon, action_random, sampled)
            if learn:
                training_reward = sum(rewards.values())
                if self.policy is None:
                    rewards_by_learner = self._learner_rewards(events, training_reward)
                    self._observe_actions(observations, actions, rewards_by_learner, next_observations, next_actions)
                else:
                    policy_reward = training_reward / 100
                    if self.individual_rewards:
                        policy_reward = tuple(value / 100 for value in self._learner_rewards(events, training_reward))
                    trajectory.append((observations, actions, old_probabilities, policy_reward))
            if self.agents and next_observations is not None:
                actions = next_actions or self._select_actions(next_observations, epsilon, action_random, sampled)
            observations = next_observations
        reward = sum(totals.values())
        if learn:
            if self.policy is None:
                for agent in self.agents:
                    agent.finish_episode(reward)
            else:
                self.rollout.append(trajectory)
        return {
            **warehouse.summary(), "reward": round(reward, 3),
            "breakdown": {term: round(value, 3) for term, value in totals.items()},
            "energy": round(energy, 2), "episode": episode, "epsilon": round(epsilon, 3) if epsilon is not None else None,
        }

    def _select_actions(self, observations, epsilon, random_source, sampled):
        return tuple(
            agent.select(observation, epsilon or 0.0, random_source, sampled)
            if observation.action_features else observation.actions[0]
            for agent, observation in zip(self.agents, observations)
        )

    @staticmethod
    def _step(warehouse, actions, observations):
        return warehouse.step(actions, observations)

    def _learner_rewards(self, events, team_reward):
        if self.individual_rewards:
            return tuple(sum(score(event, self.reward_weights).values()) if event is not None else 0.0 for event in events)
        return (team_reward,) * len(self.agents)

    def _observe_actions(self, observations, actions, rewards, next_observations, next_actions):
        for index, (agent, observation, action, reward) in enumerate(zip(self.agents, observations, actions, rewards)):
            if observation.action_features:
                successor = next_observations[index] if next_observations else None
                if successor is not None and not successor.action_features:
                    successor = None
                next_action = next_actions[index] if next_actions and successor is not None else None
                agent.observe(observation, action, reward, successor, next_action)

    def advance(self, batch_size):
        remaining = min(batch_size, self.total - len(self.history))
        batch = []
        frames = None
        for index in range(remaining):
            result, frames = self._episode(self.scenarios.choice(self.cases), learn=True, trace=index == remaining - 1)
            self.history.append(result)
            batch.append(result)
            if self.policy is not None and (
                len(self.rollout) == self.policy.settings.rollout_episodes or len(self.history) == self.total
            ):
                self.policy.update(self.rollout, self.random)
                self.rollout.clear()
            if self.select_fleet_checkpoint:
                episode = len(self.history)
                at_interval = episode * 2 >= self.total and episode % OPERATIONS_CHECKPOINT_INTERVAL == 0
                if at_interval or episode == self.total:
                    from study_evaluation import consider_operations_checkpoint

                    models = (self.policy,) if self.policy is not None else self.agents
                    consider_operations_checkpoint(self.environment, self, models, episode)
        return {"episodes": batch, "frames": frames, "complete": len(self.history) == self.total}

    def replay(self, case=None, *, trace=True, sample=None):
        result, frames = collect_episode(self.evaluation_steps(case, trace=trace, sample=sample), trace)
        return {"result": result, "frames": frames}

    def evaluation_steps(self, case=None, *, trace=True, sample=None):
        if case is None:
            case = self.cases[0]
        if case not in self.cases:
            raise ValueError("Choose a scenario from the run's evaluation panel.")
        random_source = None if sample is None else Random(self.seed ^ (0xF202 + 97 * self.cases.index(case) + sample))
        result = yield from self._episode_steps(case, learn=False, trace=trace, random_source=random_source)
        return self.compare(case, result)

    def compare(self, case, result):
        result["optimal_steps"] = len(fleet_route(*case))
        return result

    def evaluate(self, *, sampled=False):
        samples = range(4) if sampled else (None,)
        return [self.replay(case, trace=False, sample=sample)["result"] for case in self.cases for sample in samples]
