from collections import deque
from dataclasses import asdict, dataclass
from functools import cache, partial
from itertools import product
from random import Random

from agents import FactoredFleetSARSA, MultiStepSARSA
from fleet import FLEET_CHARGERS, FleetObservation, FleetRun, policy_observation
from warehouse import (
    ACTIONS, BATTERY_CAPACITY, CHARGE_RATE, DOCK, ENERGY_SCALE, IDLE_ENERGY, LAYOUT, MOVE_ENERGY, PACKING_STATION,
    PICK_BAYS, REWARD_TERMS, TABULAR_DEFAULTS, WAIT, RewardWeights, legal_moves, move_target, resolve_aisle_moves,
)


SHIFT_TICKS = 80
SHIFT_TRAINING_CHARGES = (22, 27, 32, 37, 42, 47, 50)
SARSA_MAX_UPDATE_STEPS = 16
CHECKPOINT_INTERVAL = 250
CHECKPOINT_RELEASE_OFFSETS = (0, -2, 2)
PACK_TICKS = 3
QUEUE_BAYS = ((6, 5), (7, 4))
CELLS = (*LAYOUT[:4], "#.##..#..#", *LAYOUT[5:])
AISLES = legal_moves(CELLS)
RELEASES = {"paced": (0, 0, 28, 40, 58, 72), "burst": tuple(tick for tick in range(0, 48, 8) for _ in range(2))}
CASES = tuple(product(RELEASES, PICK_BAYS))


@dataclass(frozen=True)
class ShiftRewardWeights(RewardWeights):
    queue_reward: float = 0
    return_reward: float = 0


SHIFT_REWARD_WEIGHTS = ShiftRewardWeights(delivery_reward=50.0, blocked_cost=0.0, failure_cost=50.0)


@cache
def distances(target):
    costs = {target: 0}
    queue = deque([target])
    while queue:
        point = queue.popleft()
        for action in AISLES[point]:
            neighbor = move_target(point, action)
            if neighbor not in costs:
                costs[neighbor] = costs[point] + 1
                queue.append(neighbor)
    return costs


@dataclass
class Order:
    id: int
    item: str
    release_tick: int
    robot: int | None = None
    assigned_tick: int | None = None
    pickup_tick: int | None = None
    queue_tick: int | None = None
    pack_start_tick: int | None = None
    pack_tick: int | None = None
    delivery_tick: int | None = None
    stranded_tick: int | None = None
    queue_wait: int = 0


@dataclass
class ShiftRobot:
    position: tuple
    charge: int = BATTERY_CAPACITY
    job: int | None = None
    depleted: bool = False
    action: int | None = None
    denials: int = 0
    waits: int = 0


@dataclass(frozen=True)
class ShiftEvent:
    energy: float
    delivered: int
    depleted: int
    active: int
    denied: int
    picked_up: int = 0
    packed: int = 0
    queued: int = 0
    returned: int = 0
    charged: float = 0
    individual: tuple = ()


class FulfillmentWarehouse:
    def __init__(self, workload, first_item=None, *, release_offset=0):
        self.manual_orders = workload == "sandbox"
        if not self.manual_orders and (workload, first_item) not in CASES:
            raise ValueError("Choose a supported fulfillment workload.")
        self.schedule = ()
        if not self.manual_orders:
            other_item = next(item for item in PICK_BAYS if item != first_item)
            self.schedule = tuple((tick + release_offset if tick else 0, (first_item, other_item)[index % 2])
                                  for index, tick in enumerate(RELEASES[workload]))
        self.workload = workload
        self.first_item = first_item
        self.robots = tuple(ShiftRobot(charger) for charger in FLEET_CHARGERS)
        self.orders = []
        self.pending = deque()
        self.stock = dict.fromkeys(PICK_BAYS, 0)
        self.reserved = dict.fromkeys(PICK_BAYS, 0)
        self.queue = deque()
        self.packing_id = None
        self.service_left = 0
        self.tick = self.stall_ticks = self.peak_queue = self.packing_ticks = 0
        self.outcome = "running"
        self.conflict = None
        self.denied = (False, False)
        self._release_and_dispatch()

    def order_for(self, robot):
        return self.orders[robot.job - 1] if robot.job is not None else None

    def _release_and_dispatch(self):
        for index in range(len(self.orders), len(self.schedule)):
            release, item = self.schedule[index]
            if release != self.tick:
                break
            self._release_order(item)
        self._dispatch()

    def _release_order(self, item):
        order = Order(len(self.orders) + 1, item, self.tick)
        self.orders.append(order)
        self.pending.append(order.id)
        self.stock[item] += 1

    def _dispatch(self):
        for index, robot in enumerate(self.robots):
            if self.pending and robot.job is None and not robot.depleted and robot.position == FLEET_CHARGERS[index]:
                order = self.orders[self.pending.popleft() - 1]
                robot.job = order.id
                order.robot = index + 1
                order.assigned_tick = self.tick
                self.reserved[order.item] += 1

    def release_parcels(self, parcels):
        for item in parcels:
            self._release_order(item)
        self._dispatch()

    def _remaining_fraction(self):
        return max(0, SHIFT_TICKS - self.tick) / SHIFT_TICKS

    def _trip_charge(self, index, order):
        home, bay = FLEET_CHARGERS[index], QUEUE_BAYS[index]
        pick = PICK_BAYS[order.item][1]
        moves = distances(pick)[home] + distances(bay)[pick] + 2 + distances(home)[DOCK]
        return min(BATTERY_CAPACITY, moves * MOVE_ENERGY + (PACK_TICKS + 1) * IDLE_ENERGY + 30)

    def _goal(self, index):
        robot = self.robots[index]
        order = self.order_for(robot)
        home = FLEET_CHARGERS[index]
        if robot.depleted or self.packing_id is not None and self.packing_id == robot.job:
            return robot.position
        if order is None or order.delivery_tick is not None:
            return home
        if order.pickup_tick is None:
            if robot.position == home and robot.charge < self._trip_charge(index, order):
                return home
            return PICK_BAYS[order.item][1]
        if order.pack_tick is not None:
            return DOCK
        if self.queue and self.queue[0] == order.id and self.packing_id is None:
            return PACKING_STATION
        return QUEUE_BAYS[index]

    def _remaining_steps(self, index, order, target, distance):
        if order is None or order.delivery_tick is not None:
            return distance
        robot = self.robots[index]
        returning = distances(FLEET_CHARGERS[index])[DOCK]
        if self.packing_id == order.id:
            return self.service_left + 1 + returning
        if order.pack_tick is not None:
            return distance + returning
        bay = QUEUE_BAYS[index]
        if order.pickup_tick is not None:
            approach = int(target != PACKING_STATION)
            return distance + approach + PACK_TICKS + 1 + returning
        pick = PICK_BAYS[order.item][1]
        if robot.position == FLEET_CHARGERS[index]:
            deficit = max(0, self._trip_charge(index, order) - robot.charge)
            distance = distances(pick)[robot.position] + (deficit + CHARGE_RATE - 1) // CHARGE_RATE
        return distance + 1 + distances(bay)[pick] + 1 + PACK_TICKS + 1 + returning

    def observe(self):
        observations = []
        for index, robot in enumerate(self.robots):
            peer = self.robots[1 - index]
            target = self._goal(index)
            if robot.depleted:
                observations.append(FleetObservation((WAIT,), (), (1.0, 0, 0, 0, 0, 0, 0, 0), 0))
                continue
            must_wait = robot.position == target
            gate_closed = target != PACKING_STATION and (self.packing_id is not None or bool(self.queue))
            actions = (WAIT,) if must_wait else tuple(
                action for action in AISLES[robot.position]
                if not gate_closed or move_target(robot.position, action) != PACKING_STATION or action == WAIT
            )
            if target == PACKING_STATION:
                actions = tuple(action for action in actions
                                if action == WAIT or move_target(robot.position, action) == PACKING_STATION)
            costs = distances(target)
            distance = costs[robot.position]
            peer_distances = distances(peer.position)
            near = peer_distances[robot.position] <= 2
            features = tuple(
                (progress, float(action == WAIT), float(destination == peer.position), float(near and action == WAIT),
                 float(near) * progress, float(near and peer_distances[destination] == 1),
                 float(must_wait))
                for action in actions
                for destination in (move_target(robot.position, action),)
                for progress in (distance - costs[destination],)
            )
            order = self.order_for(robot)
            value = (
                1.0, 1.0, distance / 25, robot.charge / BATTERY_CAPACITY,
                float(order is not None and order.pickup_tick is not None),
                float(order is not None and order.pack_tick is not None),
                self._remaining_fraction(), float(near),
            )
            key = (
                robot.position, target, order.item if order else None,
                order is not None and order.pickup_tick is not None,
                order is not None and order.pack_tick is not None,
                robot.charge // (5 * ENERGY_SCALE), peer.position if near else None, actions,
            )
            remaining = self._remaining_steps(index, order, target, distance)
            observations.append(FleetObservation(actions, features, value, remaining, key))
        return tuple(observations)

    def policy_observations(self, local_peer_state=False, tabular=False):
        observations = []
        for index, robot in enumerate(self.robots):
            peer = self.robots[1 - index]
            order = self.order_for(robot)
            home = FLEET_CHARGERS[index]
            carrying = order is not None and order.pickup_tick is not None
            packed = order is not None and order.pack_tick is not None
            at_service = self.packing_id is not None and self.packing_id == robot.job
            can_enter = self.packing_id is None and self.queue and self.queue[0] == robot.job
            gate_closed = (self.packing_id is not None or self.queue) and not can_enter
            if order is None or order.delivery_tick is not None:
                target = home
            elif not carrying:
                target = PICK_BAYS[order.item][1]
            elif packed:
                target = DOCK
            else:
                target = PACKING_STATION if can_enter or at_service else QUEUE_BAYS[index]
            actions = (WAIT,) if robot.depleted or at_service else tuple(
                action for action in AISLES[robot.position]
                if action == WAIT or not gate_closed or move_target(robot.position, action) != PACKING_STATION
            )
            peer_position = peer.position
            if local_peer_state and all(move_target(robot.position, action) != peer_position for action in actions):
                peer_position = None
            observations.append(policy_observation(
                actions, position=robot.position, peer=peer.position, target=target, home=home,
                charge=robot.charge, carrying=carrying, packed=packed, remaining=self._remaining_fraction(),
                key=(robot.position, peer_position, target, carrying, packed, robot.charge // (5 * ENERGY_SCALE)),
                active=not robot.depleted, tabular=tabular,
            ))
        return tuple(observations)

    def targets(self, actions):
        return tuple(move_target(robot.position, action) if robot.charge >= MOVE_ENERGY else robot.position
                     for robot, action in zip(self.robots, actions))

    def step(self, actions, observations=None, *, track_individual=False):
        if self.outcome != "running":
            raise RuntimeError("Start another fulfillment shift after termination.")
        observations = self.observe() if observations is None else observations
        if len(actions) != 2 or any(type(action) is not int or action not in observation.actions
                                    for action, observation in zip(actions, observations)):
            raise ValueError("Choose one allowed action per AMR.")
        origins = tuple(robot.position for robot in self.robots)
        targets = self.targets(actions)
        decision = resolve_aisle_moves(*origins, *targets)
        self.conflict = decision.conflict
        self.denied = (decision.primary_denied, decision.scripted_denied)
        existing_packing = self.packing_id
        assigned_orders = tuple(self.order_for(robot) for robot in self.robots)
        active = energy = depleted = delivered = 0
        charge_added = 0
        individual = []
        self.tick += 1
        for order_id in self.queue:
            self.orders[order_id - 1].queue_wait += 1
        for index, (robot, action, target, denied) in enumerate(zip(self.robots, actions, targets, self.denied)):
            robot.action = action
            if robot.depleted:
                if track_individual:
                    individual.append(ShiftEvent(0, 0, 0, 0, 0))
                continue
            assigned = robot.job is not None
            active += assigned
            robot.denials += denied
            destination = robot.position if denied else target
            stayed = destination == robot.position
            robot.waits += stayed and robot.job is not None
            spend = IDLE_ENERGY if stayed else MOVE_ENERGY
            charging = action == WAIT and robot.position == FLEET_CHARGERS[index]
            spent = added = 0
            if charging:
                added = min(CHARGE_RATE, BATTERY_CAPACITY - robot.charge)
                robot.charge += added
                charge_added += added
            else:
                spent = min(spend, robot.charge)
                energy += spent
                robot.charge = max(0, robot.charge - spend)
            robot.position = destination
            if robot.charge == 0 and robot.position != FLEET_CHARGERS[index]:
                robot.depleted = True
                depleted += 1
                order = self.order_for(robot)
                if order is not None and order.delivery_tick is None:
                    order.stranded_tick = self.tick
                if robot.job in self.queue:
                    self.queue.remove(robot.job)
                if self.packing_id is not None and self.packing_id == robot.job:
                    self.packing_id, self.service_left = None, 0
                staged = 0
            else:
                staged = self._service(index, action, existing_packing)
                delivered += staged
            if track_individual:
                order = assigned_orders[index]
                individual.append(ShiftEvent(
                    spent / ENERGY_SCALE, staged, int(robot.depleted), int(assigned), int(denied),
                    int(order is not None and order.pickup_tick == self.tick),
                    int(order is not None and order.pack_tick == self.tick),
                    int(order is not None and order.queue_tick == self.tick),
                    int(order is not None and order.delivery_tick is not None and robot.job is None),
                    added / ENERGY_SCALE,
                ))
        self.stall_ticks += bool(self.conflict and origins == tuple(robot.position for robot in self.robots))
        self.peak_queue = max(self.peak_queue, len(self.queue))
        returned = sum(order is not None and order.delivery_tick is not None and robot.job is None
                       for robot, order in zip(self.robots, assigned_orders))
        self._release_and_dispatch()
        if not self.manual_orders and self.tick == SHIFT_TICKS:
            self.outcome = "delivered" if all(order.delivery_tick is not None for order in self.orders) else "shift_ended"
        return ShiftEvent(energy / ENERGY_SCALE, delivered, depleted, active, sum(self.denied),
                          sum(order is not None and order.pickup_tick == self.tick for order in assigned_orders),
                          sum(order is not None and order.pack_tick == self.tick for order in assigned_orders),
                          sum(order is not None and order.queue_tick == self.tick for order in assigned_orders),
                          returned, charge_added / ENERGY_SCALE, tuple(individual))

    def _service(self, index, action, existing_packing):
        robot = self.robots[index]
        order = self.order_for(robot)
        if order is None:
            return 0
        if order.delivery_tick is not None:
            if robot.position == FLEET_CHARGERS[index]:
                robot.job = None
        elif order.pickup_tick is None:
            if robot.position == PICK_BAYS[order.item][1] and action == WAIT:
                order.pickup_tick = self.tick
                self.stock[order.item] -= 1
                self.reserved[order.item] -= 1
        elif order.pack_tick is not None:
            if robot.position == DOCK:
                order.delivery_tick = self.tick
                return 1
        elif existing_packing == order.id:
            self.service_left -= 1
            self.packing_ticks += 1
            if not self.service_left:
                order.pack_tick = self.tick
                self.packing_id = None
        elif self.queue and self.queue[0] == order.id and self.packing_id is None and robot.position == PACKING_STATION:
            self.packing_id, self.service_left = self.queue.popleft(), PACK_TICKS
            order.pack_start_tick = self.tick
        elif order.queue_tick is None and robot.position == QUEUE_BAYS[index]:
            order.queue_tick = self.tick
            self.queue.append(order.id)
        return 0

    def metrics(self):
        completed = [order for order in self.orders if order.delivery_tick is not None]
        return {
            "released": len(self.orders), "orders_completed": len(completed), "backlog": len(self.orders) - len(completed),
            "unassigned": len(self.pending), "queue_wait_ticks": sum(order.queue_wait for order in self.orders),
            "mean_cycle_ticks": round(sum(order.delivery_tick - order.release_tick for order in completed) / len(completed), 2)
            if completed else None,
            "peak_queue": self.peak_queue, "packing_ticks": self.packing_ticks,
            "throughput": round(100 * len(completed) / (max(1, self.tick) if self.manual_orders else SHIFT_TICKS), 2),
            "first_denials": self.robots[0].denials, "second_denials": self.robots[1].denials,
            "first_waits": self.robots[0].waits, "second_waits": self.robots[1].waits,
            "stall_ticks": self.stall_ticks, "depletions": sum(robot.depleted for robot in self.robots),
        }

    def summary(self):
        return {
            **self.metrics(), "steps": self.tick, "outcome": self.outcome, "workload": self.workload,
            "first_item": self.first_item, "blocked": 0,
            "waits": sum(robot.waits for robot in self.robots),
        }

    def frame(self, event=None, rewards=None):
        robots = []
        for index, robot in enumerate(self.robots):
            order = self.order_for(robot)
            robots.append({
                "robot": robot.position, "present": True, "order": order.item if order else None,
                "order_id": order.id if order else None, "action": ACTIONS[robot.action] if robot.action is not None else None,
                "outcome": "depleted" if robot.depleted else "running",
                "cargo": order.item if order and order.pickup_tick is not None and order.delivery_tick is None else None,
                "charge": robot.charge / ENERGY_SCALE, "charge_capacity": BATTERY_CAPACITY / ENERGY_SCALE,
                "denials": robot.denials, "denied": self.denied[index], "waits": robot.waits,
                "pickup_tick": order.pickup_tick if order else None, "pack_tick": order.pack_tick if order else None,
                "delivery_tick": order.delivery_tick if order else None, "target": self._goal(index),
            })
        return {
            "layout": "fulfillment", "robot": robots[0]["robot"], "second_robot": robots[1]["robot"],
            "fleet": robots, "tick": self.tick, "outcome": self.outcome, "rewards": rewards or {},
            "conflict": self.conflict, "stall_ticks": self.stall_ticks,
            "shift": {
                **self.metrics(), "queue": list(self.queue), "packing_id": self.packing_id,
                "service_left": self.service_left, "stock": dict(self.stock), "reserved": dict(self.reserved),
                "orders": [asdict(order) for order in (
                    (self.order_for(robot) for robot in self.robots) if self.manual_orders else self.orders
                ) if order is not None],
            },
        }


def shift_rewards(event, _outcome, weights=SHIFT_REWARD_WEIGHTS):
    return {
        "Delivery": weights.delivery_reward * event.delivered,
        "Time": -weights.time_cost * event.active,
        "Energy": -weights.energy_cost * event.energy,
        "Blocked": -weights.blocked_cost * event.denied,
        "Failure": -weights.failure_cost * event.depleted,
        "Pickup": weights.pickup_reward * event.picked_up,
        "Packing": weights.packing_reward * event.packed,
        "Queue": getattr(weights, "queue_reward", 0) * event.queued,
        "Return": getattr(weights, "return_reward", 0) * event.returned,
        "Charge": getattr(weights, "charge_reward", 0) * event.charged,
    }


def dispatch_actions(warehouse, observations):
    origins = tuple(robot.position for robot in warehouse.robots)
    priority = next((index for index, robot in enumerate(warehouse.robots)
                     if (order := warehouse.order_for(robot)) and order.pack_tick is not None
                     and order.delivery_tick is None), 1)
    choices = []
    for indices in product(*(range(len(item.actions)) for item in observations)):
        actions = tuple(item.actions[index] for item, index in zip(observations, indices))
        targets = warehouse.targets(actions)
        decision = resolve_aisle_moves(*origins, *targets)
        if decision.conflict is None:
            progress = tuple(item.action_features[index][0] if item.action_features else 0
                             for item, index in zip(observations, indices))
            choices.append(((sum(progress), progress[priority], -actions.count(WAIT)), actions))
    return max(choices)[1]


@cache
def fulfillment_reference(case, *, weights=SHIFT_REWARD_WEIGHTS):
    warehouse = FulfillmentWarehouse(*case)
    frames = [warehouse.frame()]
    while warehouse.outcome == "running":
        observations = warehouse.observe()
        actions = dispatch_actions(warehouse, observations)
        event = warehouse.step(actions, observations)
        frames.append(warehouse.frame(event, shift_rewards(event, warehouse.outcome, weights)))
    return frames


def shift_passed(result):
    return result["orders_completed"] >= 4 and not (
        result["depletions"] or result["blocked"] or result["stall_ticks"]
    )


class FulfillmentRun(FleetRun):
    environment = "continuous_fulfillment"
    cases = CASES
    warehouse_type = FulfillmentWarehouse
    reward_weights = SHIFT_REWARD_WEIGHTS
    rewards = staticmethod(shift_rewards)
    reward_terms = (*REWARD_TERMS, "Queue", "Return")

    def __init__(self, *, local_peer_state=False, individual_rewards=False, varied_shift_charge=False,
                 sarsa_update_steps=1, factored_sarsa=False, select_v7_checkpoint=False, **settings):
        if type(local_peer_state) is not bool or (local_peer_state and settings.get("algorithm") not in TABULAR_DEFAULTS):
            raise ValueError("The adjacent-peer state is available for Q-learning and SARSA.")
        if type(individual_rewards) is not bool or (individual_rewards and settings.get("algorithm") not in TABULAR_DEFAULTS):
            raise ValueError("Individual rewards are available for Q-learning and SARSA.")
        if type(varied_shift_charge) is not bool:
            raise ValueError("Choose whether to vary the training shift's starting charges.")
        if type(sarsa_update_steps) is not int or not 1 <= sarsa_update_steps <= SARSA_MAX_UPDATE_STEPS:
            raise ValueError(f"Use 1 to {SARSA_MAX_UPDATE_STEPS} SARSA update steps.")
        if sarsa_update_steps != 1 and settings.get("algorithm") != "sarsa":
            raise ValueError("SARSA update steps require SARSA.")
        if type(factored_sarsa) is not bool or (factored_sarsa and settings.get("algorithm") != "sarsa"):
            raise ValueError("Factored action values are available for V7 SARSA.")
        if factored_sarsa and sarsa_update_steps != 1:
            raise ValueError("Factored SARSA uses one-step updates.")
        if type(select_v7_checkpoint) is not bool or (select_v7_checkpoint and not factored_sarsa):
            raise ValueError("Development checkpoint selection requires factored SARSA.")
        self.sarsa_update_steps = sarsa_update_steps
        self.factored_sarsa = factored_sarsa
        self.select_v7_checkpoint = select_v7_checkpoint
        self.selected_episode = None
        self.best_checkpoint = None
        self.local_peer_state = local_peer_state
        self.individual_rewards = individual_rewards
        super().__init__(**settings)
        self.shift_charges = Random(self.seed ^ 0xC4A63E) if varied_shift_charge else None

    def frozen_shift(self, case, release_offset, seed, *, trace):
        original = self.warehouse_type
        self.warehouse_type = partial(FulfillmentWarehouse, release_offset=release_offset)
        try:
            return self._episode(case, learn=False, trace=trace, random_source=Random(seed))
        finally:
            self.warehouse_type = original

    def _consider_checkpoint(self, episode):
        results = [
            self.frozen_shift(case, offset, 8201 + case_index + self.seed * 101, trace=False)[0]
            for offset in CHECKPOINT_RELEASE_OFFSETS
            for case_index, case in enumerate(self.cases)
        ]
        rank = (
            sum(shift_passed(result) for result in results),
            sum(result["orders_completed"] for result in results),
            -sum(result["depletions"] for result in results),
            -sum(result["mean_cycle_ticks"] or SHIFT_TICKS for result in results),
            -sum(result["energy"] for result in results),
            -sum(result["first_denials"] + result["second_denials"] for result in results),
        )
        if self.best_checkpoint is None or rank > self.best_checkpoint[0]:
            self.best_checkpoint = (rank, [{key: row.copy() for key, row in agent.values.items()} for agent in self.agents])
            self.selected_episode = episode

    def advance(self, batch_size):
        if not self.select_v7_checkpoint:
            return super().advance(batch_size)
        cursor = len(self.history)
        end = min(cursor + batch_size, self.total)
        midpoint = ((self.total + 2 * CHECKPOINT_INTERVAL - 1) // (2 * CHECKPOINT_INTERVAL)) * CHECKPOINT_INTERVAL
        episodes, frames = [], None
        while cursor < end:
            next_checkpoint = max(midpoint, (cursor // CHECKPOINT_INTERVAL + 1) * CHECKPOINT_INTERVAL)
            boundary = min(end, next_checkpoint)
            batch = super().advance(boundary - cursor)
            episodes.extend(batch["episodes"])
            frames = batch["frames"]
            cursor = boundary
            if cursor == next_checkpoint or cursor == self.total:
                self._consider_checkpoint(cursor)
            if cursor == self.total:
                for agent, weights in zip(self.agents, self.best_checkpoint[1]):
                    agent.values.clear()
                    agent.values.update(weights)
                self.best_checkpoint = None
        return {"episodes": episodes, "frames": frames, "complete": cursor == self.total}

    def _create_agent(self, seed, defaults, alpha, gamma, initial_q):
        if self.sarsa_update_steps == 1 and not self.factored_sarsa:
            return super()._create_agent(seed, defaults, alpha, gamma, initial_q)
        parameters = (
            len(ACTIONS), defaults["gamma"] if gamma is None else gamma,
            defaults["alpha"] if alpha is None else alpha,
            defaults["initial_q"] if initial_q is None else initial_q,
        )
        if self.factored_sarsa:
            return FactoredFleetSARSA(*parameters)
        return MultiStepSARSA(*parameters, self.sarsa_update_steps)

    def _warehouse_for_episode(self, case, learn):
        warehouse = super()._warehouse_for_episode(case, learn)
        if learn and self.shift_charges is not None:
            for robot in warehouse.robots:
                robot.charge = ENERGY_SCALE * self.shift_charges.choice(SHIFT_TRAINING_CHARGES)
        return warehouse

    def _observations(self, warehouse):
        if not self.legacy_policy and self.algorithm in TABULAR_DEFAULTS:
            return warehouse.policy_observations(local_peer_state=self.local_peer_state, tabular=True)
        return super()._observations(warehouse)

    def _step(self, warehouse, actions, observations):
        return warehouse.step(actions, observations, track_individual=self.individual_rewards)

    def _learner_rewards(self, events, team_reward):
        if self.individual_rewards:
            return tuple(sum(shift_rewards(event, None, self.reward_weights).values()) for event in events.individual)
        return super()._learner_rewards(events, team_reward)

    @staticmethod
    def energy_spent(event):
        return event.energy

    def compare(self, case, result):
        reference = fulfillment_reference(case, weights=self.reward_weights)[-1]["shift"]
        return {**result, "reference_orders": reference["orders_completed"], "reference_backlog": reference["backlog"]}


class FulfillmentSandbox:
    parcel_limit = 24

    def __init__(self, run=None):
        self.run = run
        self.warehouse = FulfillmentWarehouse("sandbox")
        self.reference = FulfillmentWarehouse("sandbox") if run is not None else None
        self.random = Random(run.seed ^ 0x5EED) if run is not None else None
        if run is not None:
            for agent in run.agents:
                agent.start_episode(len(run.history), False)

    def frame(self, event=None, rewards=None):
        frame = self.warehouse.frame(event, rewards)
        if self.reference is not None:
            frame["reference"] = self.reference.metrics()
        return frame

    def step(self, parcels):
        if not isinstance(parcels, list) or len(parcels) > self.parcel_limit or any(
            not isinstance(item, str) or item not in PICK_BAYS for item in parcels
        ):
            raise ValueError(f"Release up to {self.parcel_limit} Carton or Refill orders per tick.")
        if self.reference is not None:
            self._dispatch_step(self.reference, parcels)
        if self.run is None:
            event = self._dispatch_step(self.warehouse, parcels)
            return self.frame(event, shift_rewards(event, self.warehouse.outcome))
        self.warehouse.release_parcels(parcels)
        observations = self.run._observations(self.warehouse)
        actions = (self.run._select_actions(observations, None, self.random, False) if self.run.policy is None
                   else self.run.policy.select(observations, None)[0])
        event = self.run._step(self.warehouse, actions, observations)
        return self.frame(event, shift_rewards(event, self.warehouse.outcome, self.run.reward_weights))

    @staticmethod
    def _dispatch_step(warehouse, parcels):
        warehouse.release_parcels(parcels)
        observations = warehouse.observe()
        return warehouse.step(dispatch_actions(warehouse, observations), observations)
