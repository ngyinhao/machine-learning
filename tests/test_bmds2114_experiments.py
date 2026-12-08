import csv
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from agents import policy_snapshot
from scripts.run_bmds2114_experiments import (
    ALGORITHMS, CONDITIONS, CONFIRMATION_SEEDS, DECISION_FIELDS, DEVELOPMENT_SEEDS, PHASES,
    Configuration, PhaseExperiment, RunResult, create_run, default_hyperparameters, digest,
    evaluation_cases, frozen_trial, json_text, paired_evidence, run_type, tuning_candidates,
)


class ExperimentProtocolTest(TestCase):
    def test_confirmation_cases_are_reserved_and_training_seeds_are_separate(self):
        self.assertTrue(set(CONFIRMATION_SEEDS).isdisjoint(DEVELOPMENT_SEEDS))
        for phase in PHASES:
            with self.subTest(phase=phase):
                validation = {json_text(case) for case in evaluation_cases(phase, "validation")}
                confirmation = {json_text(case) for case in evaluation_cases(phase, "confirmation")}
                self.assertTrue(validation.isdisjoint(confirmation))

    def test_both_ppo_implementations_receive_the_tuned_setting(self):
        for phase in ("v0", "v6", "v7"):
            with self.subTest(phase=phase):
                default = Configuration("ppo", run_type(phase).reward_weights, default_hyperparameters(phase, "ppo"))
                for candidate in (default, *tuning_candidates(default).values()):
                    run = create_run(phase, candidate, seed=37, episodes=1)
                    policy = run.agent if phase == "v0" else run.policy
                    self.assertEqual(policy.settings.actor_learning_rate, candidate.hyperparameters["actor_learning_rate"])

    def test_paired_rule_uses_the_first_differing_metric_and_requires_support(self):
        def results(completed, ticks):
            return [RunResult(str(seed), seed, 2, {
                "completed": value, "completion_cost_ticks": ticks, "blocked": 0, "energy": ticks,
            }) for seed, value in enumerate(completed)]

        faster_with_one_win = results((1, 0, 0, 0, 0, 0, 0, 0), 10)
        slower_reference = results((0,) * 8, 100)
        evidence = paired_evidence("v0", faster_with_one_win, slower_reference)
        self.assertEqual(evidence["metric"], "completed")
        self.assertFalse(evidence["supported"])
        self.assertTrue(paired_evidence("v0", results((1,) * 8, 10), slower_reference)["supported"])
        self.assertFalse(paired_evidence("v0", slower_reference, slower_reference)["supported"])

    def test_validation_selects_a_supported_change_and_rejects_a_one_seed_gain(self):
        experiment = PhaseExperiment("v0", "test", None, 1, {})
        experiment.writers["decisions"] = csv.DictWriter(StringIO(), DECISION_FIELDS)

        def results(ticks):
            return [RunResult(str(seed), seed, 1, {"completed": 1, "completion_cost_ticks": value,
                                                   "blocked": 0, "energy": value})
                    for seed, value in enumerate(ticks)]

        candidates = {
            "default": results((30,) * 8),
            "outlier": results((7,) + (30,) * 7),
            "consistent": results((29,) * 8),
        }
        self.assertEqual(experiment.select_change("tuning", candidates, candidates, "default"), "consistent")

    def test_frozen_evaluation_repeats_without_mutating_the_policy(self):
        for phase in ("v0", "v6", "v7"):
            for algorithm in ALGORITHMS:
                with self.subTest(phase=phase, algorithm=algorithm):
                    config = Configuration(algorithm, run_type(phase).reward_weights, default_hyperparameters(phase, algorithm))
                    run = create_run(phase, config, seed=37, episodes=2)
                    run.advance(run.total)
                    agents = (run.agent,) if phase == "v0" else ((run.policy,) if run.policy else run.agents)
                    before = digest([policy_snapshot(agent) for agent in agents])
                    case = evaluation_cases(phase, "confirmation")[0]
                    expected = frozen_trial(phase, run, case, evaluation_seed=8118)
                    self.assertEqual(frozen_trial(phase, run, case, evaluation_seed=8118), expected)
                    self.assertEqual(digest([policy_snapshot(agent) for agent in agents]), before)
                    self.assertEqual(len(run.history), 2)

    def test_export_reuses_equivalent_configurations_and_matches_trials(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            experiment = PhaseExperiment("v0", "test", output, 2, {"validation": (37,), "confirmation": (41,)})
            self.assertEqual(experiment.collect(), 18)

            def read(suffix):
                with (output / f"test-v0-{suffix}.csv").open(newline="", encoding="utf-8") as stream:
                    return list(csv.DictReader(stream))

            runs = {row["run_id"]: row for row in read("runs")}
            self.assertEqual(len(read("training")), 36)
            trials = read("trials")
            self.assertEqual(len(trials), 22)
            self.assertEqual({trial["run_id"] for trial in trials}, set(runs))
            for row in trials:
                self.assertEqual(row["training_seed"], runs[row["run_id"]]["training_seed"])
            confirmation = [row for row in read("summary") if row["stage"] == "confirmation"
                            and row["metric"] == "completed"]
            for algorithm in ALGORITHMS:
                rows = [row for row in confirmation if row["algorithm"] == algorithm]
                self.assertEqual({row["candidate"] for row in rows}, set(CONDITIONS))
                self.assertEqual(len({row["run_ids_json"] for row in rows}), 1)
                self.assertEqual(runs[json.loads(rows[0]["run_ids_json"])[0]]["training_seed"], "41")
            with self.assertRaises(FileExistsError):
                experiment.collect()
