from unittest import TestCase

from dashboard_api import DashboardSession
from fleet import FLEET_LOW_CHARGE_CASES, FLEET_STANDARD_CASES
from fulfillment import ShiftEvent, shift_rewards
from warehouse import BATTERY_CAPACITY, RewardWeights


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
                self.assertEqual(config["reward_weights"], {
                    "delivery_reward": delivery, "time_cost": 0.2, "energy_cost": 0.05,
                    "blocked_cost": blocked, "failure_cost": failure,
                })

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

    def test_warm_start_requires_an_explicit_request(self):
        scratch = DashboardSession()
        self.start(scratch, "charging_dock")
        self.assertEqual(scratch.run.pretraining_episodes, 0)

        warm = DashboardSession()
        self.start(warm, "charging_dock", warm_start=True)
        self.assertEqual(warm.run.pretraining_episodes, 12)

    def test_invalid_weights_and_retired_presets_are_rejected(self):
        for settings in (
            {"profile": "sparse"}, {"exposure_cost": 0}, {"reward_weights": []},
            {"reward_weights": {"time_cost": True}}, {"reward_weights": {"energy_cost": float("inf")}},
            {"reward_weights": {"blocked_cost": -1}}, {"reward_weights": {"exposure_cost": 0}},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.start(DashboardSession(), **settings)
