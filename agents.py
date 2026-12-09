from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from math import exp, isfinite
from operator import mul
from random import Random


FLEET_ACTION_PRIOR = (2.4, -1.5, -0.8, 0.0, 0.0, 0.0, 0.0)


def collect_episode(steps, trace):
    frames = [] if trace else None
    while True:
        try:
            frame = next(steps)
        except StopIteration as completed:
            return completed.value, frames
        if trace:
            frames.append(frame)


def policy_snapshot(agent):
    if isinstance(agent, TabularTD):
        return {"values": list(agent.values.items())}
    if isinstance(agent, DQN):
        return {layer: getattr(agent.network, layer) for layer in ("inputs", "hidden", "output")}
    if isinstance(agent, SoftmaxPolicy):
        return {"preferences": list(agent.preferences.items())}
    if isinstance(agent, FleetPPO):
        return {"actors": agent.actors}
    raise ValueError("This learner does not support saved evaluation.")


def restore_policy(agent, snapshot):
    def vector(values, size):
        if not isinstance(values, list) or len(values) != size or any(
            type(value) not in (int, float) or not -1e100 <= value <= 1e100 or not isfinite(value)
            for value in values
        ):
            raise ValueError("The saved policy contains invalid weights.")
        return values.copy()

    def state_key(value, depth=0):
        if isinstance(value, list) and depth < 4 and len(value) <= 16:
            return tuple(state_key(part, depth + 1) for part in value)
        if value is None or type(value) in (int, bool, str):
            return value
        raise ValueError("The saved policy contains an invalid state.")

    if not isinstance(snapshot, dict):
        raise ValueError("The saved policy is invalid.")
    if isinstance(agent, (TabularTD, SoftmaxPolicy)):
        field = "values" if isinstance(agent, TabularTD) else "preferences"
        entries = snapshot.get(field)
        if not isinstance(entries, list):
            raise ValueError("The saved policy table is invalid.")
        table = getattr(agent, field)
        table.clear()
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], list):
                raise ValueError("The saved policy table is invalid.")
            table[state_key(entry[0])] = vector(entry[1], len(agent.initial))
        return
    target = agent.network if isinstance(agent, DQN) else agent
    fields = ("inputs", "hidden", "output") if isinstance(agent, DQN) else ("actors",)
    for field in fields:
        rows = snapshot.get(field)
        expected = getattr(target, field)
        if not isinstance(rows, list) or len(rows) != len(expected):
            raise ValueError("The saved policy has an incompatible network.")
        setattr(target, field, [vector(row, len(template)) for row, template in zip(rows, expected)])


class Agent:
    uses_epsilon = False
    select_before_update = False

    @staticmethod
    def key(state):
        if hasattr(state, "key"):
            return state.key
        position, _, returning, *mission = state
        return position, returning, *mission

    def start_episode(self, episode, learn):
        pass

    def observe(self, state, action, reward, next_state, next_action):
        pass

    def finish_episode(self, reward):
        pass


def greedy(values, random_source, actions=None):
    if actions is None:
        actions = range(len(values))
    best = max(values[action] for action in actions)
    return random_source.choice([action for action in actions if values[action] == best])


def exploration_rate(episode, total, minimum, decay_fraction):
    progress = (episode - 1) / max(1, (total - 1) * decay_fraction)
    return max(minimum, 1 - progress)


class TabularTD(Agent):
    uses_epsilon = True
    select_before_update = True

    def __init__(self, actions, gamma, on_policy, alpha, initial_q, valid_actions):
        self.initial = (initial_q,) * actions
        self.values = defaultdict(lambda: list(self.initial))
        self.gamma = gamma
        self.on_policy = on_policy
        self.alpha = alpha
        self.valid_actions = valid_actions

    def allowed(self, state):
        return state.actions if self.valid_actions is None else self.valid_actions[state[0]]

    def initial_values(self, state):
        prior = getattr(state, "action_prior", None)
        if prior is None:
            return self.initial
        return tuple(value + 10 * preference for value, preference in zip(self.initial, prior))

    def values_for_update(self, state):
        key = self.key(state)
        values = self.values.get(key)
        if values is None:
            values = self.values[key] = list(self.initial_values(state))
        return values

    def select(self, state, epsilon, random_source, learn):
        actions = self.allowed(state)
        if random_source.random() < epsilon:
            guide = getattr(state, "guide", None)
            if guide is not None and random_source.random() < 0.8:
                return guide
            return random_source.choice(actions)
        values = self.values.get(self.key(state)) or self.initial_values(state)
        return greedy(values, random_source, actions)

    def observe(self, state, action, reward, next_state, next_action):
        target = reward
        if next_state is not None:
            future = self.values_for_update(next_state)
            estimate = future[next_action] if self.on_policy else max(
                future[option] for option in self.allowed(next_state)
            )
            target += self.gamma * estimate
        current = self.values_for_update(state)
        current[action] += self.alpha * (target - current[action])


class MultiStepSARSA(TabularTD):
    def __init__(self, actions, gamma, alpha, initial_q, update_steps):
        super().__init__(actions, gamma, True, alpha, initial_q, None)
        self.update_steps = update_steps
        self.transitions = deque()
        self.discounts = tuple(gamma ** index for index in range(update_steps + 1))

    def observe(self, state, action, reward, next_state, next_action):
        self.transitions.append((state, action, reward))
        if len(self.transitions) == self.update_steps:
            target = 0.0 if next_state is None else (
                self.discounts[self.update_steps] * self.values_for_update(next_state)[next_action]
            )
            self._update_oldest(target)

    def finish_episode(self, reward):
        while self.transitions:
            self._update_oldest(0.0)

    def _update_oldest(self, target):
        target += sum(discount * transition[2] for discount, transition in zip(self.discounts, self.transitions))
        state, action, _ = self.transitions.popleft()
        current = self.values_for_update(state)
        current[action] += self.alpha * (target - current[action])


class FactoredFleetSARSA(TabularTD):
    update_weights = (0.35, 0.55, 0.25, 0.20)
    weight_sum = sum(update_weights)

    def __init__(self, actions, gamma, alpha, initial_q):
        super().__init__(actions, gamma, True, alpha, initial_q, None)
        self.zero_values = (0.0,) * actions
        self.visits = defaultdict(int)

    @staticmethod
    def component_keys(state):
        position, peer, target, carrying, packed, battery = state.key
        base = position, target, carrying, packed
        return (("base", *base), ("charge", *base, battery), ("peer", *base, peer), ("joint", *state.key))

    def values_for(self, keys, update=False):
        starts = (self.initial, self.zero_values, self.zero_values, self.zero_values)
        if update:
            return tuple(self.values.setdefault(key, list(initial)) for key, initial in zip(keys, starts))
        return tuple(self.values.get(key, initial) for key, initial in zip(keys, starts))

    def select(self, state, epsilon, random_source, learn):
        if learn and epsilon and random_source.random() < epsilon:
            return random_source.choice(state.actions)
        values = self.values_for(self.component_keys(state))
        return greedy([sum(parts) for parts in zip(*values)], random_source, state.actions)

    def observe(self, state, action, reward, next_state, next_action):
        if next_state is not None:
            successor = self.values_for(self.component_keys(next_state))
            reward += self.gamma * sum(values[next_action] for values in successor)
        components = self.values_for(self.component_keys(state), update=True)
        delta = reward - sum(values[action] for values in components)
        visit = state.key, action
        self.visits[visit] += 1
        factor = max(0.25, (1 + self.visits[visit] / 80) ** -0.6)
        for values, weight in zip(components, self.update_weights):
            values[action] += self.alpha * weight * factor * delta / self.weight_sum


def activate(value):
    return value if value > 0 else 0.01 * value


class QNetwork:
    def __init__(self, width, height, horizon, actions, random_source, *, feature_count=None):
        hidden = 16
        self.width = width
        self.cells = width * height
        self.horizon = horizon
        self.feature_count = feature_count
        inputs = feature_count if feature_count is not None else self.cells + 3
        self.inputs = [self._weights(hidden, 0.5, random_source) for _ in range(inputs)]
        self.hidden = [self._weights(hidden + 1, 0.35, random_source) for _ in range(hidden)]
        self.output = [self._weights(hidden + 1, 0.25, random_source) for _ in range(actions)]

    @staticmethod
    def _weights(count, scale, random_source):
        return [random_source.uniform(-scale, scale) for _ in range(count)]

    def _active_inputs(self, state):
        if self.feature_count is not None:
            return tuple(enumerate(state.features))
        (column, row), remaining, returning = state
        return (
            (row * self.width + column, 1.0),
            (self.cells, remaining / self.horizon),
            (self.cells + 1, 1.0),
            (self.cells + 2, float(returning)),
        )

    def _forward(self, state):
        active_inputs = self._active_inputs(state)
        first = [
            activate(sum(weight * value for weight, (_, value) in zip(weights, active_inputs)))
            for weights in zip(*(self.inputs[index] for index, _ in active_inputs))
        ]
        first.append(1.0)
        second = [activate(sum(map(mul, weights, first))) for weights in self.hidden]
        second.append(1.0)
        values = [sum(map(mul, weights, second)) for weights in self.output]
        return active_inputs, first, second, values

    def values(self, state):
        return self._forward(state)[-1]

    def train(self, state, action, target):
        active_inputs, first, second, values = self._forward(state)
        output_error = max(-1.0, min(1.0, values[action] - target))
        output_weights = self.output[action]
        second_errors = [
            output_error * weight * (1.0 if activation > 0 else 0.01)
            for weight, activation in zip(output_weights[:-1], second)
        ]
        first_errors = [
            sum(map(mul, weights, second_errors)) * (1.0 if activation > 0 else 0.01)
            for weights, activation in zip(zip(*self.hidden), first[:-1])
        ]

        self._update(output_weights, second, output_error)
        for weights, error in zip(self.hidden, second_errors):
            self._update(weights, first, error)
        for index, value in active_inputs:
            self._update(self.inputs[index], first_errors, value)

    @staticmethod
    def _update(weights, features, error):
        step = 0.015 * error
        for index, value in enumerate(features):
            weights[index] -= step * value


class DQN(Agent):
    uses_epsilon = True

    def __init__(self, width, height, horizon, actions, gamma, seed,
                 valid_actions=None, potential=None, *, feature_count=None):
        self.random = Random(seed)
        self.network = QNetwork(width, height, horizon, actions, self.random, feature_count=feature_count)
        self.target = deepcopy(self.network)
        self.replay = deque(maxlen=5000)
        self.transitions = 0
        self.gamma = gamma
        self.valid_actions = valid_actions
        self.potential = potential
        self.layout_aware = feature_count is not None

    def allowed(self, state):
        return state.actions if self.layout_aware else self.valid_actions[state[0]]

    @staticmethod
    def values(network, state):
        values = network.values(state)
        prior = getattr(state, "action_prior", None)
        return values if prior is None else [value + 0.1 * preference for value, preference in zip(values, prior)]

    def select(self, state, epsilon, random_source, learn):
        actions = self.allowed(state)
        if random_source.random() < epsilon:
            guide = getattr(state, "guide", None)
            if guide is not None and random_source.random() < 0.8:
                return guide
            return random_source.choice(actions)
        return greedy(self.values(self.network, state), random_source, actions)

    def observe(self, state, action, reward, next_state, next_action):
        if self.potential is not None:
            next_potential = self.potential(next_state) if next_state is not None else 0.0
            reward += self.gamma * next_potential - self.potential(state)
        self.replay.append((state, action, reward / 100.0, next_state))
        self.transitions += 1
        if len(self.replay) >= 128 and self.transitions % 4 == 0:
            for sample_state, sample_action, sample_reward, sample_next in self.random.sample(self.replay, 4):
                target = sample_reward
                if sample_next is not None:
                    values = self.values(self.target, sample_next)
                    target += self.gamma * max(values[action] for action in self.allowed(sample_next))
                prior = getattr(sample_state, "action_prior", None)
                if prior is not None:
                    target -= 0.1 * prior[sample_action]
                self.network.train(sample_state, sample_action, target)
        if self.transitions % 250 == 0:
            self.target = deepcopy(self.network)


class SoftmaxPolicy(Agent):
    def __init__(self, actions, gamma):
        self.actions = range(actions)
        self.initial = (0.0,) * actions
        self.preferences = defaultdict(lambda: list(self.initial))
        self.gamma = gamma

    def allowed(self, state):
        return getattr(state, "actions", self.actions)

    def logits(self, state):
        logits = self.preferences.get(self.key(state), self.initial)
        prior = getattr(state, "action_prior", None)
        return logits if prior is None else tuple(value + offset for value, offset in zip(logits, prior))

    def probabilities(self, state):
        logits = self.logits(state)
        actions = self.allowed(state)
        peak = max(logits[action] for action in actions)
        weights = [0.0] * len(logits)
        for action in actions:
            weights[action] = exp(logits[action] - peak)
        total = sum(weights)
        return [weight / total for weight in weights]

    def select(self, state, epsilon, random_source, learn):
        if learn:
            return random_source.choices(self.actions, self.probabilities(state))[0]
        return greedy(self.logits(state), random_source, self.allowed(state))

    def _improve(self, state, action, probabilities, step):
        logits = self.preferences[self.key(state)]
        for index, probability in enumerate(probabilities):
            logits[index] += step * ((index == action) - probability)


class Reinforce(SoftmaxPolicy):
    def __init__(self, actions, gamma):
        super().__init__(actions, gamma)
        self.trajectory = []
        self.baseline = 0.0

    def observe(self, state, action, reward, next_state, next_action):
        self.trajectory.append((state, action, self.probabilities(state), reward / 100.0))

    def finish_episode(self, reward):
        discounted = 0.0
        for index in range(len(self.trajectory) - 1, -1, -1):
            state, action, probabilities, step_reward = self.trajectory[index]
            discounted = step_reward + self.gamma * discounted
            step = 0.12 * self.gamma**index * (discounted - self.baseline)
            self._improve(state, action, probabilities, step)
        self.baseline += 0.05 * (discounted - self.baseline)
        self.trajectory.clear()


class ActorCritic(SoftmaxPolicy):
    def __init__(self, actions, gamma):
        super().__init__(actions, gamma)
        self.critic = defaultdict(float)
        self.discount = 1.0

    def start_episode(self, episode, learn):
        if learn:
            self.discount = 1.0

    def observe(self, state, action, reward, next_state, next_action):
        key = self.key(state)
        future = self.critic.get(self.key(next_state), 0.0) if next_state is not None else 0.0
        error = reward / 100.0 + self.gamma * future - self.critic[key]
        self.critic[key] += 0.2 * error
        self._improve(state, action, self.probabilities(state), 0.25 * self.discount * error)
        self.discount *= self.gamma


@dataclass(frozen=True)
class FleetPPOSettings:
    actor_learning_rate: float = 0.002
    critic_learning_rate: float = 0.005
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    epochs: int = 3
    rollout_episodes: int = 10


class FleetPPO:
    def __init__(self, *, centralized, settings=FleetPPOSettings(), actor_features=7, value_features=8):
        self.centralized = centralized
        self.settings = settings
        self.actors = [[0.0] * actor_features for _ in range(2)]
        self.critics = [[0.0] * (2 * value_features)] if centralized else [[0.0] * value_features for _ in range(2)]

    @staticmethod
    def probabilities(weights, observation):
        logits = [sum(map(mul, weights, features)) for features in observation.action_features]
        peak = max(logits)
        probabilities = [exp(logit - peak) for logit in logits]
        total = sum(probabilities)
        return [probability / total for probability in probabilities]

    def select(self, observations, random_source):
        actions = []
        old_probabilities = []
        for weights, observation in zip(self.actors, observations):
            if not observation.action_features:
                actions.append(observation.actions[0])
                old_probabilities.append(1.0)
                continue
            probabilities = self.probabilities(weights, observation)
            index = (random_source.choices(range(len(probabilities)), probabilities)[0] if random_source
                     else max(range(len(probabilities)), key=probabilities.__getitem__))
            actions.append(observation.actions[index])
            old_probabilities.append(probabilities[index])
        return tuple(actions), tuple(old_probabilities)

    def update(self, rollout, random_source):
        gamma = self.settings.gamma
        gae_lambda = self.settings.gae_lambda
        actor_samples = [[], []]
        critic_samples = [[] for _ in self.critics]
        for trajectory in rollout:
            next_values = [0.0] * len(self.critics)
            advantages = [0.0] * len(self.critics)
            for observations, actions, previous_probabilities, reward in reversed(trajectory):
                inputs = tuple(observation.value_features for observation in observations)
                if self.centralized:
                    inputs = (inputs[0] + inputs[1],)
                values = [sum(map(mul, weights, features)) for weights, features in zip(self.critics, inputs)]
                for index, features in enumerate(inputs):
                    learner_reward = reward[index] if isinstance(reward, tuple) else reward
                    delta = learner_reward + gamma * next_values[index] - values[index]
                    advantages[index] = delta + gamma * gae_lambda * advantages[index]
                    critic_samples[index].append((features, values[index] + advantages[index]))
                for index, (observation, action, probability) in enumerate(
                        zip(observations, actions, previous_probabilities)):
                    if observation.action_features:
                        advantage = advantages[0 if self.centralized else index]
                        actor_samples[index].append((observation, observation.actions.index(action), probability, advantage))
                next_values = values
        for weights, samples in zip(self.actors, actor_samples):
            self._update_actor(weights, samples, random_source)
        for weights, samples in zip(self.critics, critic_samples):
            for _ in range(self.settings.epochs):
                random_source.shuffle(samples)
                for features, target in samples:
                    error = target - sum(map(mul, weights, features))
                    for index, feature in enumerate(features):
                        weights[index] += self.settings.critic_learning_rate * error * feature / len(weights)

    def _update_actor(self, weights, samples, random_source):
        if not samples:
            return
        clip_ratio = self.settings.clip_ratio
        mean = sum(sample[-1] for sample in samples) / len(samples)
        deviation = (sum((sample[-1] - mean)**2 for sample in samples) / len(samples) + 1e-8)**0.5
        for _ in range(self.settings.epochs):
            random_source.shuffle(samples)
            for observation, action, old_probability, raw_advantage in samples:
                probabilities = self.probabilities(weights, observation)
                advantage = (raw_advantage - mean) / deviation
                ratio = probabilities[action] / old_probability
                if (advantage > 0 and ratio > 1 + clip_ratio) or (advantage < 0 and ratio < 1 - clip_ratio):
                    continue
                for index, features in enumerate(zip(*observation.action_features)):
                    gradient = features[action] - sum(map(mul, probabilities, features))
                    weights[index] += self.settings.actor_learning_rate * ratio * advantage * gradient


@dataclass(frozen=True)
class PPOSettings:
    actor_learning_rate: float = 0.25
    critic_learning_rate: float = 0.2
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    epochs: int = 4


class PPO(SoftmaxPolicy):
    def __init__(self, actions, gamma, seed, settings=PPOSettings()):
        super().__init__(actions, gamma)
        self.settings = settings
        self.critic = defaultdict(float)
        self.trajectory = []
        self.random = Random(seed)

    def observe(self, state, action, reward, next_state, next_action):
        self.trajectory.append((state, action, self.probabilities(state)[action], reward / 100.0))

    def finish_episode(self, reward):
        samples = []
        advantage = next_value = 0.0
        for state, action, old_probability, step_reward in reversed(self.trajectory):
            value = self.critic.get(self.key(state), 0.0)
            delta = step_reward + self.gamma * next_value - value
            advantage = delta + self.gamma * self.settings.gae_lambda * advantage
            samples.append((state, action, old_probability, advantage, value + advantage))
            next_value = value
        self.trajectory.clear()

        for _ in range(self.settings.epochs):
            self.random.shuffle(samples)
            for state, action, old_probability, advantage, target in samples:
                probabilities = self.probabilities(state)
                ratio = probabilities[action] / old_probability
                if ((advantage > 0 and ratio <= 1 + self.settings.clip_ratio)
                        or (advantage < 0 and ratio >= 1 - self.settings.clip_ratio)):
                    self._improve(state, action, probabilities, self.settings.actor_learning_rate * ratio * advantage)
                key = self.key(state)
                self.critic[key] += self.settings.critic_learning_rate * (target - self.critic[key])


class FactoredLayoutPPO(PPO):
    update_weights = (0.35, 0.55, 0.1)

    @staticmethod
    def component_keys(state):
        distance, service, battery, at_charger = state.key
        navigation = distance, service, battery if at_charger else None, at_charger
        return (("navigation", *navigation), ("battery", *state.key), ("walls", *navigation, state.actions))

    def logits(self, state):
        components = (self.preferences.get(key, self.initial) for key in self.component_keys(state))
        return tuple(sum(values) for values in zip(*components))

    def _improve(self, state, action, probabilities, step):
        for key, weight in zip(self.component_keys(state), self.update_weights):
            values = self.preferences[key]
            for index, probability in enumerate(probabilities):
                values[index] += step * weight * ((index == action) - probability)
