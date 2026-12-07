import json
from unittest import TestCase

from dashboard_api import DashboardSession


class SavedPolicyTest(TestCase):
    def test_restored_policy_matches_frozen_evaluation(self):
        for environment, algorithm in (
            ("navigation", "q_learning"),
            ("navigation", "dqn"),
            ("multiple_layouts", "sarsa"),
            ("continuous_fulfillment", "ppo"),
        ):
            with self.subTest(environment=environment, algorithm=algorithm):
                training = DashboardSession()
                started = training.dispatch("start", {
                    "episodes": 25, "seed": 42, "algorithm": algorithm, "environment": environment,
                })
                run_id = {"run_id": started["run_id"]}
                with self.assertRaisesRegex(ValueError, "Finish training"):
                    training.dispatch("checkpoint", run_id)
                for cursor in (0, 10, 20):
                    training.dispatch("advance", {**run_id, "cursor": cursor})
                if environment == "continuous_fulfillment":
                    result = training.run.replay(training.run.cases[2], sample=1)
                else:
                    result = training.run.replay()
                archive = json.loads(json.dumps({
                    "config": started["config"], "history": training.run.history,
                    "policy": training.dispatch("checkpoint", run_id),
                    "replay": {"result": result["result"], "policy_mode": "sampled", "fleet_case": 2},
                    "factory": {"floor": {}},
                }))

                studio = DashboardSession()
                initial = studio.dispatch("factory-start", {
                    "archive": archive, "sample": int(environment == "continuous_fulfillment"),
                })
                frames = [initial["frame"]]
                identifier = initial["evaluation_id"]
                for cursor in range(len(result["frames"]) - 1):
                    request = {"evaluation_id": identifier, "cursor": cursor}
                    step = studio.dispatch("factory-step", request)
                    self.assertEqual(studio.dispatch("factory-step", request), step)
                    frames.append(step["frame"])
                self.assertEqual(frames, result["frames"])
                self.assertEqual(step["result"], result["result"])
                self.assertIsNone(studio.run)
