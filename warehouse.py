from collections import deque
from copy import copy
from dataclasses import dataclass, replace
from functools import cache
from random import Random

from agents import ActorCritic, DQN, FactoredLayoutPPO, PPO, PPOSettings, Reinforce, TabularTD, collect_episode, exploration_rate


LAYOUT = (
    "##########",
    "#........#",
    "#........#",
    "#.######.#",
    "#.##..##.#",
    "#S......D#",
    "#.##..##.#",
    "#.##..##.#",
    "#........#",
    "##########",
)
START = (1, 5)
DOCK = (8, 5)
CHARGER = START
PACKING_STATION = (7, 5)
ENERGY_SCALE = 10
MOVE_ENERGY = 10
IDLE_ENERGY = 2
BATTERY_CAPACITY = 50 * ENERGY_SCALE
CHARGE_RATE = ENERGY_SCALE
BATTERY_STARTS = {"full": BATTERY_CAPACITY, "low": 12 * ENERGY_SCALE}
BATTERY_PROTOCOLS = {"full": ("full",), "low": ("low",), "mixed": tuple(BATTERY_STARTS), "varied": tuple(BATTERY_STARTS)}
LAYOUT_BATTERY_PROTOCOLS = {**BATTERY_PROTOCOLS, "varied_low": ("full", "low", "low", "low")}
VARIED_START_CHARGES = {"full": (40, 44, 46, 50), "low": (10, 12, 16, 20)}
CHARGE_BUCKET_MAX = 25
PICK_BAYS = {
    "CARTON": ("A", (2, 2)),
    "REFILL": ("B", (7, 8)),
}
ACTIONS = ("Up", "Right", "Down", "Left", "Wait")
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))
WAIT = ACTIONS.index("Wait")
HORIZON = 100
OPERATIONS_CHECKPOINT_INTERVAL = 750
GAMMA = 0.98
EXPLORATION_DEFAULTS = {"epsilon_min": 0.05, "decay_fraction": 0.8}
TABULAR_DEFAULTS = {
    "q_learning": {"alpha": 1.0, "gamma": 0.85, "epsilon_min": 0.02, "decay_fraction": 0.85, "initial_q": 100.0},
    "sarsa": {"alpha": 0.25, "gamma": GAMMA, **EXPLORATION_DEFAULTS, "initial_q": 0.0},
}
SUCCESS_OUTCOMES = ("delivered", "returned")
FAILURE_OUTCOMES = ("depleted", "timeout")
REWARD_TERMS = ("Delivery", "Time", "Energy", "Blocked", "Failure", "Pickup", "Packing", "Charge")
ORIGINAL_LAYOUT = "original"
TRAINING_LAYOUTS = (ORIGINAL_LAYOUT, "parallel")
HELD_OUT_LAYOUT = "cross_aisle"
TRANSFER_LAYOUT = "offset_transfer"
GENERATED_LAYOUT_PROTOCOLS = ("generated", "generated_offset")
LAYOUT_PROGRESS_LIMIT = 25
SCRIPT_RELEASE_TICKS = (7, 10)
RESERVED_RELEASE_TICKS = (8, 11, 6, 12)
TRAFFIC_VALIDATION_TICKS = (5, 13)
REPLENISHMENT_ROUTE = ((4, 4), (4, 5), (5, 5), (5, 6), (5, 6), (5, 5), (4, 5), (4, 4))
REPLENISHMENT_STEP = 4


@dataclass(frozen=True)
class RewardWeights:
    delivery_reward: float = 100.0
    time_cost: float = 0.2
    energy_cost: float = 0.05
    blocked_cost: float = 1.0
    failure_cost: float = 100.0
    pickup_reward: float = 0.0
    packing_reward: float = 0.0
    charge_reward: float = 0.0
    top_up_reward: float = 0.0


NAVIGATION_REWARD_WEIGHTS = RewardWeights()


@dataclass(frozen=True)
class FloorPlan:
    name: str
    cells: tuple
    start: tuple
    dock: tuple
    packing_station: tuple
    pick_bays: dict


FLOOR_PLANS = {
    ORIGINAL_LAYOUT: FloorPlan("Original", LAYOUT, START, DOCK, PACKING_STATION, PICK_BAYS),
    "parallel": FloorPlan(
        "Parallel aisles",
        (
            "##########", "#........#", "#.##.##..#", "#.##.##..#", "#.##.##..#",
            "#S.......#", "#.##.##..#", "#.##.##..#", "#.......D#", "##########",
        ),
        (1, 5), (8, 8), (7, 8), {"CARTON": ("A", (1, 3)), "REFILL": ("B", (7, 3))},
    ),
    HELD_OUT_LAYOUT: FloorPlan(
        "Offset cross-aisle",
        (
            "##########", "#........#", "#.###.##.#", "#.###.##.#", "#........#",
            "#.##.###.#", "#S##.###.#", "#.##.###.#", "#.......D#", "##########",
        ),
        (1, 6), (8, 8), (7, 8), {"CARTON": ("A", (4, 4)), "REFILL": ("B", (6, 4))},
    ),
}

TRANSFER_FLOOR = FloorPlan(
    "Offset transfer floor",
    (
        "##########", "##########", "#........#", "#.####.#.#", "#.####.###",
        "#........#", "#.##.###.#", "#S##.###.#", "#.......D#", "##########",
    ),
    (1, 7), (8, 8), (7, 8), {"CARTON": ("A", (4, 5)), "REFILL": ("B", (6, 5))},
)

def walkable(cell, layout=LAYOUT):
    column, row = cell
    return 0 <= row < len(layout) and 0 <= column < len(layout[row]) and layout[row][column] != "#"


def move_target(position, action):
    horizontal, vertical = MOVES[action]
    return position[0] + horizontal, position[1] + vertical


def nearby_offset(position, peer):
    horizontal, vertical = (other - own for own, other in zip(position, peer))
    return (horizontal, vertical) if abs(horizontal) + abs(vertical) <= 2 else None


def legal_moves(layout):
    return {
        (column, row): tuple(
            action for action, (horizontal, vertical) in enumerate(MOVES)
            if walkable((column + horizontal, row + vertical), layout)
        )
        for row, cells in enumerate(layout)
        for column, marker in enumerate(cells)
        if marker != "#"
    }


FLOOR_ACTIONS = {layout: legal_moves(plan.cells) for layout, plan in FLOOR_PLANS.items()}
VALID_ACTIONS = FLOOR_ACTIONS[ORIGINAL_LAYOUT]


@cache
def generated_layouts():
    source = Random(789572)
    catalog = {}
    for index in range(96):
        rows = set(source.sample(range(1, 9), source.choice((2, 3, 4))))
        columns = set(source.sample(range(1, 9), source.choice((2, 3, 4))))
        cells = tuple(
            "".join(
                "." if 0 < column < 9 and 0 < row < 9 and (row in rows or column in columns) else "#"
                for column in range(10)
            )
            for row in range(10)
        )
        actions = legal_moves(cells)
        start, dock, pack, carton, refill = source.sample(list(actions), 5)
        floor = FloorPlan(f"Generated training floor {index + 1}", cells, start, dock, pack,
                          {"CARTON": ("A", carton), "REFILL": ("B", refill)})
        catalog[f"generated-{index}"] = floor, actions
    return catalog


@cache
def offset_training_layouts():
    source = Random(203501)
    catalog = dict(list(generated_layouts().items())[:32])
    reserved = {
        tuple(tuple(cell != "#" for cell in row) for row in floor.cells)
        for floor in (FLOOR_PLANS[HELD_OUT_LAYOUT], TRANSFER_FLOOR)
    }
    for index in range(128):
        while True:
            top, middle, bottom = source.choice((1, 2)), source.choice((3, 4, 5)), source.choice((7, 8))
            upper, lower = source.sample(range(2, 8), 2)
            points = {(column, row) for row in (top, middle, bottom) for column in range(1, 9)}
            points.update((column, row) for column in (1, 8) for row in range(top, bottom + 1))
            points.update((upper, row) for row in range(top, middle + 1))
            points.update((lower, row) for row in range(middle, bottom + 1))
            mirrored = source.choice((True, False))
            cells = tuple("".join("." if (column, row) in points else "#" for column in range(10))
                          for row in range(10))
            if mirrored:
                cells = tuple(row[::-1] for row in cells)
            if tuple(tuple(cell != "#" for cell in row) for row in cells) not in reserved:
                break
        start = (8 if mirrored else 1, source.randrange(middle + 1, bottom))
        dock = (1 if mirrored else 8, bottom)
        pack = (source.choice((2, 3)) if mirrored else source.choice((6, 7)), bottom)
        carton, refill = ((column, middle) for column in source.sample(range(2, 8), 2))
        floor = FloorPlan(f"Offset training floor {index + 1}", cells, start, dock, pack,
                          {"CARTON": ("A", carton), "REFILL": ("B", refill)})
        catalog[f"offset-training-{index}"] = floor, legal_moves(cells)
    return catalog


@cache
def distances_to(layout, target):
    distances = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for action in FLOOR_ACTIONS[layout][cell]:
            horizontal, vertical = MOVES[action]
            neighbor = cell[0] + horizontal, cell[1] + vertical
            if neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                queue.append(neighbor)
    return distances


@dataclass(frozen=True)
class Transition:
    action: int
    blocked: bool
    energy: float
    outcome: str
    charged: int = 0
    picked_up: bool = False
    packed: bool = False
    top_up: int = 0


@dataclass(frozen=True)
class LayoutObservation:
    features: tuple
    actions: tuple
    guide: int | None
    remaining_steps: int


@dataclass(frozen=True)
class PolicyObservation:
    features: tuple
    actions: tuple
    key: tuple
    motion_actions: tuple = ()


class Warehouse:
    def __init__(self, *, round_trip=None, order=None, battery_case=None, packing=False,
                 layout=ORIGINAL_LAYOUT):
        if not isinstance(layout, str):
            raise ValueError("Choose a supported floor plan.")
        if layout in FLOOR_PLANS:
            self.floor, self.legal_actions = FLOOR_PLANS[layout], FLOOR_ACTIONS[layout]
        else:
            floor = (TRANSFER_FLOOR, legal_moves(TRANSFER_FLOOR.cells)) if layout == TRANSFER_LAYOUT else (
                offset_training_layouts().get(layout) if layout.startswith("offset-training-")
                else generated_layouts().get(layout)
            )
            if floor is None:
                raise ValueError("Choose a supported floor plan.")
            self.floor, self.legal_actions = floor
        self.layout = layout
        if order is not None and order not in self.floor.pick_bays:
            raise ValueError("Choose an item stocked at a pick bay.")
        if battery_case is not None and battery_case not in BATTERY_STARTS:
            raise ValueError("Choose a supported starting charge.")
        if packing and order is None:
            raise ValueError("Packing requires a stocked-rack order.")
        if round_trip is not None and (type(round_trip) is not bool or (round_trip and order is not None)):
            raise ValueError("Only navigation supports a return home.")
        self.position = self.floor.start
        self.tick = 0
        self.outcome = "running"
        self.round_trip = bool(round_trip)
        self.delivery_tick = None
        self.order = order
        self.cargo = None
        self.pickup_tick = None
        self.packing = packing
        self.pack_tick = None
        self.battery_case = battery_case
        self.battery_capacity = BATTERY_CAPACITY
        self.initial_charge = BATTERY_STARTS.get(battery_case)
        self.charge = self.initial_charge
        self.peak_charge = self.initial_charge
        self.charge_ticks = 0
        self.charge_added = 0

    @property
    def state(self):
        navigation = self.position, HORIZON - self.tick, self.delivery_tick is not None
        if self.order is not None:
            navigation += (self.order, self.cargo)
        if self.packing:
            navigation += (self.pack_tick is not None,)
        if self.charge is not None:
            navigation += (self.charge,)
        return navigation

    def policy_observation(self, charge_bucket=0):
        actions = self.legal_actions[self.position]
        pickup = self.floor.pick_bays[self.order][1] if self.order is not None else self.floor.dock
        features = (
            *(coordinate / 9 for coordinate in self.position),
            *(coordinate / 9 for coordinate in pickup),
            *(coordinate / 9 for coordinate in self.floor.dock),
            *(coordinate / 9 for coordinate in self.floor.packing_station),
            *(coordinate / 9 for coordinate in self.floor.start),
            float(self.order is not None), float(self.cargo is not None), float(self.packing),
            float(self.pack_tick is not None), float(self.delivery_tick is not None), float(self.round_trip),
            (HORIZON - self.tick) / HORIZON,
            1.0 if self.charge is None else self.charge / self.battery_capacity,
            *(float(self.layout == layout) for layout in FLOOR_PLANS),
            *(float(action in actions) for action in range(len(ACTIONS))),
        )
        state = self.state
        if charge_bucket and self.charge is not None:
            charge_index = 6 if self.packing else 5
            state = (*state[:charge_index], self.charge // charge_bucket, *state[charge_index + 1:])
        return PolicyObservation(features, actions, (self.layout, self.position, *state[2:]))

    def relative_policy_observation(self, charge_bucket):
        legal_actions = self.legal_actions[self.position]
        stage = 0 if self.cargo is None else 1 if self.pack_tick is None else 2
        target = (self.floor.pick_bays[self.order][1], self.floor.packing_station, self.floor.dock)[stage]
        target_delta = tuple(goal - current for goal, current in zip(target, self.position))
        horizontal_sign, vertical_sign = (-1 if delta < 0 else 1 for delta in target_delta)
        motion_actions = tuple(MOVES.index((horizontal * horizontal_sign, vertical * vertical_sign))
                               for horizontal, vertical in MOVES)
        actions = tuple(action for action, motion in enumerate(motion_actions) if motion in legal_actions)
        home_delta = ((self.floor.start[0] - self.position[0]) * horizontal_sign,
                      (self.floor.start[1] - self.position[1]) * vertical_sign)
        charge = self.charge // charge_bucket
        at_charger = self.position == self.floor.start
        distance = tuple(abs(delta) for delta in target_delta)
        group = tuple(min(delta, 3) for delta in distance)
        service = stage if group == (0, 0) else stage == 2
        features = (
            *(value / 9 for value in (*distance, *home_delta)),
            *(float(stage == index) for index in range(3)),
            self.charge / self.battery_capacity,
            float(at_charger),
            *(float(action in actions) for action in range(len(ACTIONS))),
        )
        return PolicyObservation(features, actions, (group, service, charge, at_charger), motion_actions)

    def layout_observation(self):
        waypoints = []
        if self.cargo is None:
            waypoints.append(self.floor.pick_bays[self.order][1])
        if self.packing and self.pack_tick is None:
            waypoints.append(self.floor.packing_station)
        waypoints.append(self.floor.dock)
        target = waypoints[0]
        distances = distances_to(self.layout, target)
        moves = distances[self.position]
        moves += sum(distances_to(self.layout, end)[start] for start, end in zip(waypoints, waypoints[1:]))
        services = len(waypoints) - 1
        demand = moves * MOVE_ENERGY + services * IDLE_ENERGY
        needs_charge = self.charge is not None and self.charge <= demand
        remaining_steps = moves + services
        feasible = True
        if needs_charge:
            charger = self.floor.start
            to_charger = distances_to(self.layout, charger)[self.position]
            detour = distances[charger] - distances[self.position]
            charger_demand = demand + detour * MOVE_ENERGY
            arrival_charge = self.charge - to_charger * MOVE_ENERGY
            feasible = arrival_charge >= 0 and charger_demand < self.battery_capacity
            deficit = charger_demand - arrival_charge
            remaining_steps += to_charger + detour + max(0, deficit // CHARGE_RATE + 1)
            target = charger
            distances = distances_to(self.layout, target)
        actions = FLOOR_ACTIONS[self.layout][self.position]
        progress = [0.0] * len(ACTIONS)
        distance = distances[self.position]
        for action in actions:
            horizontal, vertical = MOVES[action]
            neighbor = self.position[0] + horizontal, self.position[1] + vertical
            progress[action] = distance - distances[neighbor]
        if self.position == target:
            progress[WAIT] = 1.0
        features = (
            *progress, *(float(action in actions) for action in range(len(ACTIONS))),
            float(needs_charge), float(feasible), float(self.cargo is not None), float(self.pack_tick is not None),
            1.0 if self.charge is None else self.charge / self.battery_capacity,
            distance / 20, (HORIZON - self.tick) / HORIZON, 1.0,
        )
        guide = max(actions, key=progress.__getitem__) if feasible else None
        remaining_steps = min(remaining_steps, LAYOUT_PROGRESS_LIMIT) if feasible else LAYOUT_PROGRESS_LIMIT
        return LayoutObservation(features, actions, guide, remaining_steps)

    def frame(self, event=None, rewards=None):
        frame = {
            "layout": self.layout,
            "robot": self.position,
            "tick": self.tick,
            "delivery_tick": self.delivery_tick,
            "outcome": self.outcome,
            "action": ACTIONS[event.action] if event else None,
            "blocked": event.blocked if event else False,
            "rewards": rewards or {},
        }
        if self.order is not None:
            frame.update(
                order=self.order, cargo=self.cargo, pickup_tick=self.pickup_tick,
                stock={item: int(item != self.order or self.pickup_tick is None) for item in self.floor.pick_bays},
            )
        if self.charge is not None:
            frame.update(
                charge=self.charge / ENERGY_SCALE,
                charge_capacity=self.battery_capacity / ENERGY_SCALE,
                charged=event.charged / ENERGY_SCALE if event else 0,
                charge_ticks=self.charge_ticks,
            )
        if self.packing:
            frame["pack_tick"] = self.pack_tick
        return frame

    def step(self, action):
        if self.outcome != "running":
            raise RuntimeError("Start another episode after termination.")
        if type(action) is not int or not 0 <= action < len(MOVES):
            raise ValueError("Invalid movement action.")
        return self._step(action)

    def _step(self, action, *, denied=False):
        candidate = move_target(self.position, action)
        blocked = action not in self.legal_actions[self.position]
        energy = IDLE_ENERGY if blocked or denied or action == WAIT else MOVE_ENERGY
        charging = self.charge is not None and self.position == self.floor.start and action == WAIT
        powered = self.charge is None or charging or self.charge >= energy
        if self.tick == 0:
            self.peak_charge = self.charge
        if not blocked and not denied and powered:
            self.position = candidate
        charged = 0
        top_up = 0
        if charging:
            charged = min(CHARGE_RATE, self.battery_capacity - self.charge)
            self.charge += charged
            top_up = max(0, self.charge - self.peak_charge)
            self.peak_charge += top_up
            self.charge_ticks += charged > 0
            self.charge_added += charged
        elif self.charge is not None:
            energy = min(self.charge, energy)
            self.charge -= energy
        self.tick += 1
        if not powered or (self.charge == 0 and self.position != self.floor.start):
            self.outcome = "depleted"
        elif (self.position == self.floor.dock and self.delivery_tick is None
              and (self.order is None or self.cargo == self.order)
              and (not self.packing or self.pack_tick is not None)):
            self.delivery_tick = self.tick
            self.cargo = None
            if not self.round_trip:
                self.outcome = "delivered"
        elif self.position == self.floor.start and self.delivery_tick is not None:
            self.outcome = "returned"
        elif (self.order is not None and self.pickup_tick is None
              and action == WAIT and self.position == self.floor.pick_bays[self.order][1]):
            self.cargo = self.order
            self.pickup_tick = self.tick
        elif (self.packing and self.pack_tick is None and self.cargo == self.order
              and action == WAIT and self.position == self.floor.packing_station):
            self.pack_tick = self.tick
        if self.outcome == "running" and self.tick == HORIZON:
            self.outcome = "timeout"

        return Transition(action, blocked, energy / ENERGY_SCALE, self.outcome, charged,
                          self.pickup_tick == self.tick, self.pack_tick == self.tick, top_up)


@dataclass(frozen=True)
class AisleDecision:
    conflict: str | None = None
    primary_denied: bool = False
    scripted_denied: bool = False


def resolve_aisle_moves(primary, scripted, primary_target, scripted_target):
    if primary_target == scripted and scripted_target == primary:
        return AisleDecision("swap", True, True)
    if primary_target == scripted_target:
        if scripted_target == scripted:
            return AisleDecision("occupied", primary_denied=True)
        if primary_target == primary:
            return AisleDecision("occupied", scripted_denied=True)
        return AisleDecision("same_cell", primary_denied=True)
    return AisleDecision()


class SharedWarehouse(Warehouse):
    def __init__(self, order, battery_case, release_tick):
        if type(release_tick) is not int or release_tick not in (
            *SCRIPT_RELEASE_TICKS, *RESERVED_RELEASE_TICKS, *TRAFFIC_VALIDATION_TICKS,
        ):
            raise ValueError("Choose a supported replenishment release tick.")
        if battery_case is None:
            raise ValueError("Shared aisles requires a starting charge.")
        super().__init__(order=order, battery_case=battery_case, packing=True)
        self.release_tick = release_tick
        self.script_index = 0
        self.script_charge = BATTERY_CAPACITY
        self.script_action = None
        self.decision = AisleDecision()
        self.primary_denials = self.scripted_denials = self.stall_ticks = 0

    @property
    def scripted_robot(self):
        return REPLENISHMENT_ROUTE[self.script_index]

    @property
    def replenished(self):
        return self.script_index >= REPLENISHMENT_STEP

    @property
    def script_parked(self):
        return self.script_index == len(REPLENISHMENT_ROUTE) - 1

    @property
    def state(self):
        return (*super().state, self.script_index, max(0, self.release_tick - self.tick))

    def _next_script_index(self):
        return self.script_index + int(self.tick >= self.release_tick and not self.script_parked)

    def _decision(self, action, scripted_target):
        can_move = self.charge >= MOVE_ENERGY and action in VALID_ACTIONS[self.position]
        primary_target = move_target(self.position, action) if can_move else self.position
        return resolve_aisle_moves(self.position, self.scripted_robot, primary_target, scripted_target)

    def policy_observation(self, charge_bucket=0, compact=False):
        observation = super().policy_observation(charge_bucket)
        if compact:
            peer = nearby_offset(self.position, self.scripted_robot)
            active = peer is not None and not self.script_parked and self.tick >= self.release_tick
            horizontal, vertical = peer or (0, 0)
            features = (*observation.features, horizontal / 2, vertical / 2, float(peer is not None), float(active))
            return PolicyObservation(features, observation.actions, (*observation.key[:-2], peer, active))
        features = (
            *observation.features,
            *(coordinate / 9 for coordinate in self.scripted_robot),
            max(0, self.release_tick - self.tick) / HORIZON,
        )
        return replace(observation, features=features)

    def layout_observation(self):
        observation = super().layout_observation()
        scripted_target = REPLENISHMENT_ROUTE[self._next_script_index()]
        decisions = [self._decision(action, scripted_target) for action in range(len(ACTIONS))]
        guide = observation.guide
        if guide is not None and (decisions[guide].primary_denied or decisions[guide].scripted_denied):
            clear = [action for action in observation.actions
                     if not decisions[action].primary_denied and not decisions[action].scripted_denied]
            if clear:
                guide = WAIT if WAIT in clear else max(clear, key=observation.features.__getitem__)
        return LayoutObservation(
            (*observation.features, *(float(decision.primary_denied) for decision in decisions),
             *(float(decision.scripted_denied) for decision in decisions)),
            observation.actions, guide, observation.remaining_steps,
        )

    def _step(self, action):
        primary, scripted = self.position, self.scripted_robot
        next_index = self._next_script_index()
        scripted_target = REPLENISHMENT_ROUTE[next_index]
        offset = (scripted_target[0] - scripted[0], scripted_target[1] - scripted[1])
        self.script_action = ACTIONS[MOVES.index(offset)]
        self.decision = self._decision(action, scripted_target)
        event = super()._step(action, denied=self.decision.primary_denied)
        if not self.decision.scripted_denied:
            self.script_index = next_index
        self.script_charge -= IDLE_ENERGY if self.scripted_robot == scripted else MOVE_ENERGY
        self.primary_denials += self.decision.primary_denied
        self.scripted_denials += self.decision.scripted_denied
        self.stall_ticks += bool(self.decision.conflict and self.position == primary and self.scripted_robot == scripted)
        return event

    def frame(self, event=None, rewards=None):
        return {
            **super().frame(event, rewards),
            **self.traffic_summary(),
            "scripted_robot": self.scripted_robot,
            "script_charge": self.script_charge / ENERGY_SCALE,
            "script_action": self.script_action,
            "conflict": self.decision.conflict,
            "primary_denied": self.decision.primary_denied,
            "scripted_denied": self.decision.scripted_denied,
        }

    def traffic_summary(self):
        return {
            "release_tick": self.release_tick, "primary_denials": self.primary_denials,
            "scripted_denials": self.scripted_denials, "stall_ticks": self.stall_ticks,
            "replenished": self.replenished, "script_parked": self.script_parked,
        }


def create_warehouse(round_trip, order, battery_case, *, packing, layout, release_tick):
    if release_tick is not None:
        if (round_trip, packing, layout) != (False, True, ORIGINAL_LAYOUT):
            raise ValueError("Shared aisles uses the original packing floor and replenishment traffic.")
        return SharedWarehouse(order, battery_case, release_tick)
    return Warehouse(round_trip=round_trip, order=order, battery_case=battery_case, packing=packing, layout=layout)


def score(event, weights=NAVIGATION_REWARD_WEIGHTS):
    return {
        "Delivery": weights.delivery_reward if event.outcome in SUCCESS_OUTCOMES else 0.0,
        "Time": -weights.time_cost,
        "Energy": -weights.energy_cost * event.energy,
        "Blocked": -weights.blocked_cost if event.blocked else 0.0,
        "Failure": -weights.failure_cost if event.outcome in FAILURE_OUTCOMES else 0.0,
        "Pickup": weights.pickup_reward if event.picked_up else 0.0,
        "Packing": weights.packing_reward if event.packed else 0.0,
        "Charge": weights.charge_reward * (event.charged / ENERGY_SCALE)
        + weights.top_up_reward * (event.top_up / ENERGY_SCALE),
    }


@cache
def fastest_route(round_trip, order=None, battery_case=None, *, packing=False, layout=ORIGINAL_LAYOUT,
                  release_tick=None):
    initial = create_warehouse(round_trip, order, battery_case,
                               packing=packing, layout=layout, release_tick=release_tick)
    queue = deque([(initial, ())])
    visited = {initial.state[:1] + initial.state[2:]}
    while queue:
        environment, route = queue.popleft()
        for action in FLOOR_ACTIONS[layout][environment.position]:
            successor = copy(environment)
            event = successor.step(action)
            if event.outcome in SUCCESS_OUTCOMES:
                return (*route, action)
            state = successor.state
            key = state[:1] + state[2:]
            if event.outcome == "running" and key not in visited:
                visited.add(key)
                queue.append((successor, (*route, action)))
    raise ValueError("No feasible route completes this mission.")


def reference_trace(round_trip, order=None, battery_case=None, *,
                    packing=False, layout=ORIGINAL_LAYOUT, release_tick=None, weights=NAVIGATION_REWARD_WEIGHTS):
    environment = create_warehouse(round_trip, order, battery_case,
                                   packing=packing, layout=layout, release_tick=release_tick)
    frames = [environment.frame()]
    for action in fastest_route(round_trip, order, battery_case, packing=packing, layout=layout,
                                release_tick=release_tick):
        event = environment.step(action)
        frames.append(environment.frame(event, score(event, weights)))
    return frames


def demo_route(order=None, battery_case=None, *, packing=False, layout=ORIGINAL_LAYOUT):
    return reference_trace(False, order, battery_case, packing=packing, layout=layout)


def shared_aisle_previews():
    previews = {
        "carton": {
            case: reference_trace(False, "CARTON", case, packing=True,
                                  release_tick=SCRIPT_RELEASE_TICKS[-1])
            for case in BATTERY_STARTS
        },
    }
    first_release = SCRIPT_RELEASE_TICKS[0]
    right = ACTIONS.index("Right")
    left = ACTIONS.index("Left")
    requests = {
        "same_cell": [right] * 2 + [WAIT] * (first_release - 2) + [right, right],
        "swap": [right] * 4 + [WAIT] * (first_release - 3) + [left, right],
        "occupied": [right] * 4 + [WAIT] * (first_release - 2) + [right, WAIT],
    }
    for name, actions in requests.items():
        environment = SharedWarehouse("CARTON", "full", first_release)
        frames = [environment.frame()]
        for action in actions:
            event = environment.step(action)
            frames.append(environment.frame(event, score(event)))
        previews[name] = frames
    return previews


def dqn_potential(state, round_trip):
    position, _, returning = state
    goal = START if returning else DOCK
    distance = sum(abs(source - target) for source, target in zip(position, goal))
    if round_trip and not returning:
        distance += sum(abs(dock - home) for dock, home in zip(DOCK, START))
    return -10 * distance


AGENTS = {
    "q_learning": TabularTD,
    "sarsa": TabularTD,
    "dqn": lambda seed, round_trip: DQN(
        len(LAYOUT[0]), len(LAYOUT), HORIZON, len(ACTIONS), GAMMA, seed,
        VALID_ACTIONS, lambda state: dqn_potential(state, round_trip),
    ),
    "reinforce": lambda seed, _round_trip: Reinforce(len(ACTIONS), GAMMA),
    "actor_critic": lambda seed, _round_trip: ActorCritic(len(ACTIONS), GAMMA),
    "ppo": lambda seed, _round_trip: PPO(len(ACTIONS), GAMMA, seed),
}


class TrainingRun:
    environments = ("navigation", "stocked_racks", "charging_dock", "pack_and_stage", "multiple_layouts", "shared_aisles")
    reward_weights = NAVIGATION_REWARD_WEIGHTS

    def __init__(self, *, episodes, seed, algorithm, round_trip=None,
                 environment="navigation", warm_start=False, alpha=None, gamma=None, epsilon_min=None,
                 decay_fraction=None, initial_q=None, packing_practice=False, layout_training="original",
                 battery_protocol="full", charge_bucket=0, reward_weights=None, compact_observation=False,
                 select_layout_checkpoint=False, factored_layout_ppo=False, actor_learning_rate=None, critic_learning_rate=None,
                 gae_lambda=None, clip_ratio=None, epochs=None,
                 _legacy_policy=False):
        if environment not in self.environments:
            raise ValueError("Choose a supported warehouse environment.")
        if not isinstance(algorithm, str) or algorithm not in AGENTS:
            raise ValueError("Choose a supported single-robot algorithm.")
        self.multiple_layouts = environment == "multiple_layouts"
        self.shared_aisles = environment == "shared_aisles"
        if type(compact_observation) is not bool or (compact_observation and not (
            self.multiple_layouts or self.shared_aisles
        )):
            raise ValueError("Compact observations are available in Multiple layouts and Shared aisles.")
        self.compact_observation = compact_observation and not _legacy_policy
        if type(select_layout_checkpoint) is not bool or (
            select_layout_checkpoint and (not self.multiple_layouts or layout_training not in GENERATED_LAYOUT_PROTOCOLS)
        ):
            raise ValueError("Layout checkpoint selection requires generated training floors.")
        self.select_layout_checkpoint = select_layout_checkpoint
        if type(factored_layout_ppo) is not bool or (
            factored_layout_ppo and (not self.multiple_layouts or not self.compact_observation or algorithm != "ppo")
        ):
            raise ValueError("Factored layout preferences require V4 PPO with the compact policy observation.")
        self.selected_episode = None
        self.operations_checkpoint = None
        self.legacy_policy = _legacy_policy
        self.uses_layout_observation = _legacy_policy and environment != "navigation" and algorithm == "dqn"
        navigation = environment == "navigation"
        if round_trip is not None and (type(round_trip) is not bool or (round_trip and not navigation)):
            raise ValueError("Only navigation supports a return home.")
        if layout_training not in ("original", "mixed", *GENERATED_LAYOUT_PROTOCOLS) or (
            layout_training != "original" and not self.multiple_layouts
        ):
            raise ValueError("Multiple training floors are available in Multiple layouts.")
        if layout_training in GENERATED_LAYOUT_PROTOCOLS and not self.compact_observation:
            raise ValueError("Generated training floors require the compact policy observation.")
        self.packing = environment == "pack_and_stage" or self.multiple_layouts or self.shared_aisles
        if packing_practice and environment != "pack_and_stage":
            raise ValueError("Packing practice applies to the Pack and stage environment.")
        battery_enabled = (self.packing or environment == "charging_dock") and not packing_practice
        battery_protocols = LAYOUT_BATTERY_PROTOCOLS if self.multiple_layouts else BATTERY_PROTOCOLS
        if not isinstance(battery_protocol, str) or battery_protocol not in battery_protocols:
            raise ValueError("Choose a supported starting-charge protocol.")
        if not battery_enabled and battery_protocol != "full":
            raise ValueError("Low-charge trials require a battery-enabled environment.")
        if type(charge_bucket) is not int or not 0 <= charge_bucket <= CHARGE_BUCKET_MAX:
            raise ValueError(f"Use a whole number from 0 to {CHARGE_BUCKET_MAX} for battery charge bands.")
        if charge_bucket and (not battery_enabled or algorithm == "dqn"):
            raise ValueError("Charge bands require a battery-enabled learner that uses a table.")
        if warm_start is not False:
            raise ValueError("Training starts from scratch.")
        self.total = episodes
        self.seed = seed
        if reward_weights is not None:
            self.reward_weights = reward_weights
        self.algorithm = algorithm
        self.round_trip = bool(round_trip)
        self.random = Random(seed)
        self.order_choices = tuple(PICK_BAYS) if environment != "navigation" else (None,)
        self.orders = Random(seed ^ 0xA11D)
        self.battery_choices = battery_protocols[battery_protocol] if battery_enabled else (None,)
        self.varied_charge = battery_protocol in ("varied", "varied_low")
        self.charge_bucket = charge_bucket * ENERGY_SCALE
        self.batteries = Random(seed ^ 0xBA77)
        self.layouts = Random(seed ^ 0xF100)
        self.releases = Random(seed ^ 0xA152)
        self.release_choices = SCRIPT_RELEASE_TICKS if self.shared_aisles else (None,)
        self.training_layouts = TRAINING_LAYOUTS if layout_training == "mixed" else (ORIGINAL_LAYOUT,)
        if layout_training == "generated":
            self.training_layouts = (*generated_layouts(), *((ORIGINAL_LAYOUT,) * 20))
        elif layout_training == "generated_offset":
            self.training_layouts = (*offset_training_layouts(), *((ORIGINAL_LAYOUT,) * 20))
        defaults = TABULAR_DEFAULTS.get(algorithm, EXPLORATION_DEFAULTS)
        self.epsilon_min = defaults["epsilon_min"] if epsilon_min is None else epsilon_min
        self.decay_fraction = defaults["decay_fraction"] if decay_fraction is None else decay_fraction
        if algorithm == "dqn" and (not self.legacy_policy or self.uses_layout_observation):
            sample = self._warehouse(self.order_choices[0], self.battery_choices[0], ORIGINAL_LAYOUT,
                                     self.release_choices[0])
            observation = self._observation(sample)
            self.agent = DQN(0, 0, HORIZON, len(ACTIONS), GAMMA, seed,
                             feature_count=len(observation.features))
        elif algorithm in TABULAR_DEFAULTS:
            valid_actions = {
                (layout, position): actions
                for layout, floor_actions in FLOOR_ACTIONS.items()
                for position, actions in floor_actions.items()
            } if self.multiple_layouts else VALID_ACTIONS
            self.agent = AGENTS[algorithm](
                len(ACTIONS), defaults["gamma"] if gamma is None else gamma, algorithm == "sarsa",
                defaults["alpha"] if alpha is None else alpha,
                defaults["initial_q"] if initial_q is None else initial_q,
                valid_actions if self.legacy_policy else None,
            )
        elif algorithm == "ppo":
            options = dict(actor_learning_rate=actor_learning_rate, critic_learning_rate=critic_learning_rate,
                           gamma=gamma, gae_lambda=gae_lambda, clip_ratio=clip_ratio, epochs=epochs)
            ppo = replace(PPOSettings(), **{name: value for name, value in options.items() if value is not None})
            policy = FactoredLayoutPPO if factored_layout_ppo else PPO
            self.agent = policy(len(ACTIONS), ppo.gamma, seed, ppo)
        else:
            self.agent = AGENTS[algorithm](seed, self.round_trip)
        self.history = []

    def _warehouse(self, order, battery_case, layout, release_tick):
        return create_warehouse(self.round_trip, order, battery_case,
                                packing=self.packing, layout=layout, release_tick=release_tick)

    def _observation(self, environment):
        if not self.legacy_policy:
            if self.compact_observation and self.multiple_layouts:
                return environment.relative_policy_observation(self.charge_bucket or 1)
            if self.compact_observation and self.shared_aisles:
                return environment.policy_observation(self.charge_bucket, compact=True)
            return environment.policy_observation(self.charge_bucket)
        if self.uses_layout_observation:
            return environment.layout_observation()
        state = environment.state
        if self.multiple_layouts:
            return (environment.layout, state[0]), *state[1:]
        return state

    def _episode(self, environment, random_source, epsilon, learn, trace, episode):
        return collect_episode(self._episode_steps(environment, random_source, epsilon, learn, trace, episode), trace)

    def _episode_steps(self, environment, random_source, epsilon, learn, trace, episode):
        if learn and self.legacy_policy:
            raise ValueError("Archived policies are available for evaluation only.")
        totals = dict.fromkeys(REWARD_TERMS, 0.0)
        if trace:
            yield environment.frame()
        self.agent.start_episode(episode, learn)
        state = self._observation(environment)
        action = self.agent.select(state, epsilon, random_source, learn)
        energy = blocked = waits = 0
        while environment.outcome == "running":
            motion = state.motion_actions[action] if self.compact_observation and self.multiple_layouts else action
            event = environment.step(motion)
            rewards = score(event, self.reward_weights)
            energy += event.energy
            blocked += event.blocked
            waits += action == WAIT
            for name, value in rewards.items():
                totals[name] += value
            if trace:
                yield environment.frame(event, rewards)

            next_state = self._observation(environment) if environment.outcome == "running" else None
            next_action = None
            if next_state is not None and self.agent.select_before_update:
                next_action = self.agent.select(next_state, epsilon, random_source, learn)
            if learn:
                self.agent.observe(state, action, sum(rewards.values()), next_state, next_action)
            if next_state is not None and not self.agent.select_before_update:
                next_action = self.agent.select(next_state, epsilon, random_source, learn)
            action = next_action
            state = next_state

        reward = sum(totals.values())
        if learn:
            self.agent.finish_episode(reward)
        summary = {
            "outcome": environment.outcome,
            "reward": round(reward, 3),
            "steps": environment.tick,
            "delivery_tick": environment.delivery_tick,
            "energy": round(energy, 2),
            "blocked": blocked,
            "waits": waits,
            "breakdown": {name: round(value, 3) for name, value in totals.items()},
        }
        if environment.order is not None:
            summary.update(order=environment.order, pickup_tick=environment.pickup_tick)
        if environment.packing:
            summary["pack_tick"] = environment.pack_tick
        if self.multiple_layouts:
            summary["layout"] = environment.layout
        if self.shared_aisles:
            summary.update(environment.traffic_summary())
        if environment.charge is not None:
            summary.update(
                battery_case=environment.battery_case,
                initial_charge=environment.initial_charge / ENERGY_SCALE,
                end_charge=environment.charge / ENERGY_SCALE,
                charge_ticks=environment.charge_ticks,
                charge_added=environment.charge_added / ENERGY_SCALE,
            )
        return summary

    def advance(self, batch_size):
        batch = []
        count = min(batch_size, self.total - len(self.history))
        frames = None
        for index in range(count):
            episode = len(self.history) + 1
            epsilon = None
            if self.agent.uses_epsilon:
                epsilon = exploration_rate(episode, self.total, self.epsilon_min, self.decay_fraction)
            order = self.orders.choice(self.order_choices)
            battery_case = self.batteries.choice(self.battery_choices)
            layout = self.layouts.choice(self.training_layouts)
            release_tick = self.releases.choice(self.release_choices)
            environment = self._warehouse(order, battery_case, layout, release_tick)
            if self.varied_charge:
                charge = self.batteries.choice(VARIED_START_CHARGES[battery_case])
                environment.charge = environment.initial_charge = charge * ENERGY_SCALE
            result, frames = self._episode(environment, self.random, epsilon, True, index == count - 1, episode)
            result.update(episode=episode, epsilon=round(epsilon, 3) if epsilon is not None else None)
            self.history.append(result)
            batch.append(result)
            if self.select_layout_checkpoint and (
                episode == self.total or episode * 2 >= self.total and episode % OPERATIONS_CHECKPOINT_INTERVAL == 0
            ):
                from study_evaluation import consider_operations_checkpoint

                consider_operations_checkpoint("multiple_layouts", self, (self.agent,), episode)
        return {"episodes": batch, "frames": frames, "complete": len(self.history) == self.total}

    def replay(self, *, order=None, battery_case=None, trace=True, layout=ORIGINAL_LAYOUT, release_tick=None):
        result, frames = collect_episode(self.evaluation_steps(
            order=order, battery_case=battery_case, trace=trace, layout=layout, release_tick=release_tick,
        ), trace)
        return {"result": result, "frames": frames}

    def evaluation_steps(self, *, order=None, battery_case=None, trace=True, layout=ORIGINAL_LAYOUT, release_tick=None):
        if not isinstance(layout, str) or layout not in FLOOR_PLANS:
            raise ValueError("Choose a supported evaluation floor.")
        if layout != ORIGINAL_LAYOUT and not self.multiple_layouts:
            raise ValueError("This run uses the original floor plan.")
        random_source = Random(self.seed ^ 0x5EED)
        if order is None:
            order = Random(self.seed ^ 0xBA5E).choice(self.order_choices)
        elif order not in self.order_choices:
            raise ValueError("This order is unavailable in the selected environment.")
        if battery_case is None:
            battery_case = self.battery_choices[0]
        elif battery_case not in self.battery_choices:
            raise ValueError("This starting charge is unavailable in the selected environment.")
        if release_tick is None:
            release_tick = self.release_choices[-1]
        if release_tick not in self.release_choices:
            raise ValueError("This replenishment release is unavailable in the selected environment.")
        environment = self._warehouse(order, battery_case, layout, release_tick)
        result = yield from self._episode_steps(environment, random_source, 0.0, False, trace, len(self.history))
        result["episode"] = len(self.history)
        result["optimal_steps"] = len(fastest_route(self.round_trip, order, battery_case,
                                                   packing=self.packing, layout=layout, release_tick=release_tick))
        return result

    def evaluate(self, layout=ORIGINAL_LAYOUT):
        return [self.replay(order=order, battery_case=battery_case, trace=False, layout=layout,
                            release_tick=release_tick)["result"]
                for order in self.order_choices for battery_case in self.battery_choices
                for release_tick in self.release_choices]

    def reference(self, order=None, battery_case=None, *, layout=ORIGINAL_LAYOUT, release_tick=None):
        if battery_case is None:
            battery_case = self.battery_choices[0]
        if release_tick is None:
            release_tick = self.release_choices[-1]
        if release_tick not in self.release_choices:
            raise ValueError("This replenishment release is unavailable in the selected environment.")
        return reference_trace(self.round_trip, order, battery_case,
                               packing=self.packing, layout=layout, release_tick=release_tick,
                               weights=self.reward_weights)
