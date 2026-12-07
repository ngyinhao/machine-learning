from unittest import TestCase

from warehouse import DOCK, TrainingRun


class DQNDeliveryTest(TestCase):
    def test_dashboard_default_one_way_greedy_replay(self):
        run = TrainingRun(
            episodes=1500, seed=42, algorithm="dqn",
        )
        run.advance(run.total)

        replay = run.replay()
        self.assertEqual(replay["result"]["outcome"], "delivered")
        delivery_tick = replay["result"]["delivery_tick"]
        self.assertEqual(replay["frames"][delivery_tick]["robot"], DOCK)
        self.assertEqual(replay["frames"][-1]["robot"], DOCK)
        self.assertEqual([result["outcome"] for result in run.evaluate()], ["delivered"])
        self.assertEqual(replay["result"]["optimal_steps"], 7)
