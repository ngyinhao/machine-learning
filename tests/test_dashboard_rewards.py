from unittest import TestCase
from unittest.mock import patch

from dashboard_api import DashboardSession, run_type_for, training_config
from fleet import FLEET_LOW_CHARGE_CASES, FLEET_STANDARD_CASES, FleetRun
from fulfillment import CASES, FulfillmentRun, ShiftEvent, fulfillment_reference, shift_rewards
from study_evaluation import PHASES, operations_panel
from warehouse import (
    BATTERY_CAPACITY, FLOOR_PLANS, HELD_OUT_LAYOUT, TRANSFER_FLOOR, TRANSFER_LAYOUT, VARIED_START_CHARGES, WAIT,
    RewardWeights, TrainingRun, Warehouse, offset_training_layouts,
)


class DashboardRewardsTest(TestCase):
    def start(self, session, environment="navigation", **settings):
        return session.dispatch("start", {
            "episodes": 25, "seed": 42, "algorithm": "q_learning", "environment": environment, **settings,
        })

    def test_defaults_follow_the_environment(self):
        for environment, delivery, blocked, failure in (
            ("navigation", 100, 1, 100),
            ("shared_aisles", 100, 1, 100),
            ("two_learning_robots", 50, 1, 100),
            ("continuous_fulfillment", 50, 0, 50),
        ):
            with self.subTest(environment=environment):
                config = self.start(DashboardSession(), environment)["config"]
                weights = {
                    "delivery_reward": delivery, "time_cost": 0.2, "energy_cost": 0.05,
                    "blocked_cost": blocked, "failure_cost": failure,
                    "pickup_reward": 0, "packing_reward": 0, "charge_reward": 0, "top_up_reward": 0,
                }
                if environment == "continuous_fulfillment":
                    weights.update(queue_reward=0, return_reward=0)
                self.assertEqual(config["reward_weights"], weights)

    def test_service_rewards_are_paid_once_per_completed_event(self):
        weights = RewardWeights(pickup_reward=5, packing_reward=20)
        warehouse = TrainingRun(environment="pack_and_stage", episodes=25, seed=42,
                                algorithm="q_learning", reward_weights=weights)
        frames = warehouse.reference("CARTON", "full")
        self.assertEqual(sum(frame["rewards"].get("Pickup", 0) for frame in frames), 5)
        self.assertEqual(sum(frame["rewards"].get("Packing", 0) for frame in frames), 20)

        frames = fulfillment_reference(CASES[0], weights=weights)
        orders = frames[-1]["shift"]["orders"]
        for term, event, amount in (("Pickup", "pickup_tick", 5), ("Packing", "pack_tick", 20)):
            total = sum(frame["rewards"].get(term, 0) for frame in frames)
            self.assertGreater(total, 0)
            self.assertEqual(total, amount * sum(order[event] is not None for order in orders))

    def test_operations_cases_reserve_floor_traffic_and_initial_charge(self):
        self.assertEqual({case["layout"] for case in operations_panel("v4", True)}, {HELD_OUT_LAYOUT})
        traffic_panels = [operations_panel("v5", False), operations_panel("v5", True), operations_panel("v5", True, True)]
        self.assertEqual([{case["release_tick"] for case in panel} for panel in traffic_panels],
                         [{7, 10}, {8, 11}, {6, 12}])
        for phase in ("v3", "v4", "v5", "v6"):
            for case in operations_panel(phase, True) + operations_panel(phase, True, True):
                if phase == "v6":
                    for category, charge in zip(case["fleet"][1:], case["initial_charges"]):
                        self.assertNotIn(charge, VARIED_START_CHARGES[category])
                else:
                    self.assertNotIn(case["charge_override"], VARIED_START_CHARGES[case["battery_case"]])

    def test_top_up_reward_does_not_pay_again_to_replace_spent_charge(self):
        from warehouse import score

        world = Warehouse(order="CARTON", battery_case="low")
        weights = RewardWeights(top_up_reward=2)
        self.assertEqual(score(world.step(WAIT), weights)["Charge"], 2)
        world.step(1)
        world.step(3)
        self.assertEqual(score(world.step(WAIT), weights)["Charge"], 0)
        self.assertEqual(score(world.step(WAIT), weights)["Charge"], 0)
        self.assertEqual(score(world.step(WAIT), weights)["Charge"], 2)

    def test_fleet_checkpoint_and_operations_cases_match_website_batches(self):
        results = []
        for websites_batches in (True, False):
            session = DashboardSession()
            started = self.start(session, PHASES["v6"], battery_protocol="varied", compact_observation=True,
                                 individual_rewards=True, select_fleet_checkpoint=True,
                                 reward_weights={"charge_reward": 0.5})
            run = {"run_id": started["run_id"]}
            if websites_batches:
                for cursor in (0, 10, 20):
                    session.dispatch("advance", {**run, "cursor": cursor})
            else:
                session.run.advance(25)
            evaluation = session.dispatch("study-evaluate", {**run, "panel": "operations-confirmation"})
            self.assertEqual(evaluation["checkpoint_episode"], 25)
            self.assertEqual(len(evaluation["trials"]), 8)
            results.append((session.run.history, evaluation))
        self.assertEqual(*results)

    def test_generated_layout_checkpoint_keeps_confirmation_floor_out_of_training(self):
        session = DashboardSession()
        started = self.start(session, PHASES["v4"], algorithm="ppo", layout_training="generated",
                             compact_observation=True, select_layout_checkpoint=True, charge_bucket=8,
                             gamma=0.99, actor_learning_rate=0.2)
        self.assertEqual(started["config"]["gamma"], 0.99)
        self.assertEqual(session.run.agent.settings.actor_learning_rate, 0.2)
        session.run.advance(25)
        self.assertTrue(any(row["layout"].startswith("generated-") for row in session.run.history))
        self.assertNotIn(HELD_OUT_LAYOUT, session.run.training_layouts)
        evaluation = session.dispatch("study-evaluate", {
            "run_id": started["run_id"], "panel": "operations-confirmation",
        })
        self.assertEqual(evaluation["checkpoint_episode"], 25)
        self.assertEqual({trial["scenario"]["layout"] for trial in evaluation["trials"]}, {HELD_OUT_LAYOUT})

    def test_extended_layout_training_preserves_varied_low_protocol(self):
        session = DashboardSession()
        started = self.start(session, PHASES["v4"], episodes=24000, battery_protocol="varied_low")
        self.assertEqual(started["config"]["battery_protocol"], "varied_low")
        self.assertEqual(session.run.total, 24000)
        self.assertEqual(session.run.battery_choices, ("full", "low", "low", "low"))
        self.assertTrue(session.run.varied_charge)
        with self.assertRaisesRegex(ValueError, "starting-charge protocol"):
            self.start(DashboardSession(), PHASES["v5"], battery_protocol="varied_low")

    def test_offset_transfer_panel_reserves_both_exact_floor_geometries(self):
        session = DashboardSession()
        started = self.start(session, PHASES["v4"], algorithm="ppo", layout_training="generated_offset",
                             compact_observation=True, select_layout_checkpoint=True, factored_layout_ppo=True,
                             battery_protocol="varied_low", charge_bucket=7)
        self.assertEqual(started["config"]["layout_training"], "generated_offset")
        self.assertTrue(any(layout.startswith("offset-training-") for layout in session.run.training_layouts))
        for held_out in (FLOOR_PLANS[HELD_OUT_LAYOUT], TRANSFER_FLOOR):
            geometry = tuple(row.replace("S", ".").replace("D", ".") for row in held_out.cells)
            self.assertNotIn(geometry, {floor.cells for floor, _ in offset_training_layouts().values()})
        session.run.advance(25)
        result = session.dispatch("study-evaluate", {"run_id": started["run_id"], "panel": "offset-transfer"})
        self.assertEqual(result["checkpoint_episode"], 25)
        self.assertEqual(len(result["trials"]), 16)
        self.assertEqual({trial["scenario"]["layout"] for trial in result["trials"]}, {HELD_OUT_LAYOUT, TRANSFER_LAYOUT})

    def test_custom_weights_apply_to_training_replay_and_reference(self):
        session = DashboardSession()
        started = self.start(session, reward_weights={"delivery_reward": 80, "time_cost": 0, "energy_cost": 0})
        run = {"run_id": started["run_id"]}
        trained = session.dispatch("advance", {**run, "cursor": 0})
        replayed = session.dispatch("replay", run)

        self.assertEqual(started["config"]["reward_weights"]["failure_cost"], 100)
        self.assertTrue(trained["episodes"])
        for episode in [*trained["episodes"], replayed["result"]]:
            self.assertEqual(episode["breakdown"]["Time"], 0)
            self.assertEqual(episode["breakdown"]["Energy"], 0)
        self.assertEqual(replayed["reference"][-1]["rewards"]["Delivery"], 80)

    def test_shift_can_charge_for_denied_moves(self):
        event = ShiftEvent(energy=1.5, delivered=1, depleted=0, active=2, denied=1)
        self.assertEqual(shift_rewards(event, "running")["Blocked"], 0)
        self.assertEqual(shift_rewards(event, "running", RewardWeights(blocked_cost=2))["Blocked"], -2)

    def test_v7_workflow_credits_match_order_events(self):
        from fulfillment import SHIFT_REWARD_WEIGHTS
        from dataclasses import replace

        weights = replace(SHIFT_REWARD_WEIGHTS, queue_reward=8, return_reward=12)
        frames = fulfillment_reference(CASES[0], weights=weights)
        orders = frames[-1]["shift"]["orders"]
        queue_credits = [frame["rewards"].get("Queue", 0) for frame in frames]
        return_credits = [frame["rewards"].get("Return", 0) for frame in frames]
        self.assertEqual(sum(queue_credits), 8 * sum(order["queue_tick"] is not None for order in orders))
        self.assertGreater(sum(return_credits), 0)
        self.assertLessEqual(sum(return_credits), 12 * sum(order["delivery_tick"] is not None for order in orders))

    def test_varied_charge_training_and_evaluation_use_distinct_charge_values(self):
        session = DashboardSession()
        started = self.start(session, "charging_dock", battery_protocol="varied", charge_bucket=5)
        self.assertEqual(started["config"]["charge_bucket"], 5)
        session.run.advance(session.run.total)
        training_charges = {episode["initial_charge"] for episode in session.run.history}
        self.assertGreater(len(training_charges), 2)
        result = session.dispatch("study-evaluate", {"run_id": started["run_id"], "panel": "charging-validation"})
        eval_charges = {trial["scenario"]["charge_override"] for trial in result["trials"]}
        self.assertEqual(eval_charges, {11, 17, 41, 49})
        self.assertFalse(eval_charges & training_charges)

    def test_v7_checkpoint_is_selected_consistently_across_batch_sizes(self):
        fits = []
        for batch_size in (510, 10):
            session = DashboardSession()
            config = self.start(session, "continuous_fulfillment", episodes=510, algorithm="sarsa",
                                factored_sarsa=True, select_v7_checkpoint=True, local_peer_state=True,
                                individual_rewards=True, varied_shift_charge=True)
            while len(session.run.history) < session.run.total:
                session.run.advance(batch_size)
            evaluation = session.dispatch("study-evaluate", {"run_id": config["run_id"], "panel": "shift-development"})
            self.assertIn(evaluation["checkpoint_episode"], (500, 510))
            self.assertEqual({trial["scenario"]["release_offset_after_tick_zero"] for trial in evaluation["trials"]},
                             {-2, 0, 2})
            fits.append((evaluation, [dict(agent.values) for agent in session.run.agents]))
        self.assertEqual(*fits)

    def test_battery_protocol_defaults_to_full_and_low_trials_are_explicit(self):
        charging = DashboardSession()
        standard = self.start(charging, "charging_dock")
        self.assertEqual(standard["config"]["battery_protocol"], "full")
        self.assertEqual(charging.run.battery_choices, ("full",))
        self.assertEqual(BATTERY_CAPACITY, 500)

        low = DashboardSession()
        low_trial = self.start(low, "charging_dock", battery_protocol="low")
        self.assertEqual(low_trial["config"]["battery_protocol"], "low")
        run = {"run_id": low_trial["run_id"]}
        trained = low.dispatch("advance", {**run, "cursor": 0})
        self.assertEqual({episode["initial_charge"] for episode in trained["episodes"]}, {12})
        replay = low.dispatch("replay", run)
        self.assertEqual({result["battery_case"] for result in replay["evaluation"]}, {"low"})
        self.assertEqual(replay["reference"][0]["charge_capacity"], 50)
        self.assertGreater(replay["reference"][-1]["charge_ticks"], 0)

        fleet = DashboardSession()
        standard_fleet = self.start(fleet, "two_learning_robots")
        self.assertEqual(standard_fleet["config"]["battery_protocol"], "full")
        self.assertEqual(fleet.run.cases, FLEET_STANDARD_CASES)

        low_fleet = DashboardSession()
        self.start(low_fleet, "two_learning_robots", battery_protocol="low")
        self.assertEqual(low_fleet.run.cases, FLEET_LOW_CHARGE_CASES)

        with self.assertRaises(ValueError):
            self.start(DashboardSession(), "continuous_fulfillment", battery_protocol="low")

    def test_legacy_warm_start_request_starts_a_fresh_run(self):
        session = DashboardSession()
        config = self.start(session, "charging_dock", warm_start=True)["config"]
        self.assertEqual(session.run.total, 25)
        self.assertFalse(session.run.agent.values)
        self.assertEqual(config["training_protocol"], "scratch")
        self.assertNotIn("warm_start", config)
        self.assertNotIn("pretraining_episodes", config)

    def test_local_and_dashboard_training_match_without_route_guidance(self):
        phases = (*TrainingRun.environments, FleetRun.environment, FulfillmentRun.environment)
        configurations = [(phase, "dqn") for phase in phases]
        configurations.extend((FulfillmentRun.environment, method) for method in ("q_learning", "sarsa", "ppo"))
        retired_methods = (
            "warehouse.Warehouse.layout_observation", "warehouse.dqn_potential",
            "fleet.FleetWarehouse.observe", "fulfillment.FulfillmentWarehouse.observe",
        )
        guards = {method: patch(method, side_effect=AssertionError(method)) for method in retired_methods}
        for guard in guards.values():
            guard.start()
            self.addCleanup(guard.stop)
        for phase, method in configurations:
            with self.subTest(phase=phase, method=method):
                settings = {"episodes": 25, "seed": 42, "algorithm": method, "environment": phase}
                local_run = run_type_for(phase)(**training_config(settings))
                website = DashboardSession()
                run_id = website.dispatch("start", settings)["run_id"]
                local_run.advance(10)
                website.dispatch("advance", {"run_id": run_id, "cursor": 0})
                self.assertEqual(local_run.history, website.run.history)

    def test_invalid_weights_and_retired_presets_are_rejected(self):
        for settings in (
            {"profile": "sparse"}, {"exposure_cost": 0}, {"reward_weights": []},
            {"reward_weights": {"time_cost": True}}, {"reward_weights": {"energy_cost": float("inf")}},
            {"reward_weights": {"blocked_cost": -1}}, {"reward_weights": {"exposure_cost": 0}},
            {"reward_weights": {"pickup_reward": 5}}, {"reward_weights": {"packing_reward": 5}},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.start(DashboardSession(), **settings)
