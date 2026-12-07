# Warehouse RL Lab Follow-up Evidence

Collected on **4 December 2026**, Singapore time, for the [Warehouse RL Lab research report](../../../Warehouse_RL_Lab_Report.md). The [evidence index](../../README.md) links the two initial series of website exports and their replay notes.

## Release and source records

| Evidence | Source | Purpose |
| --- | --- | --- |
| Initial website study | Private Warehouse RL Lab dashboard, 1 and 4 December 2026. The CSVs record the effective settings. | Observe training, replay frozen policies, and inspect route and dispatch traces. |
| Additional live V4 test | Private Warehouse RL Lab Site v15, source `6b5e663756215c54425edfd1edd71a164b8506c3`. | Verify tabular Q-learning on the original training floor using the deployed dashboard. |
| Controlled batches | Packaged Site v14 runtime, source `34a6a258e0a9b0614aae2db4f91eb703e8fc8c9d`, `dist/` in the release checkout. | Repeat cases across training seeds, match tick exposure, ablate inputs, and pair frozen policies with their references. |

## Live V4 Q-learning replay

In the v15 dashboard, select **Multiple layouts**, **Q-learning**, **Original only**, 500 episodes, seed 42, and the default settings. Train, save **Download CSV**, and use **Policy evaluation** on the original and offset cross-aisle floors. The [original website CSV](v4-live-q-original-seed-42.csv) contains 500 completed training episodes across 11,723 ticks. Every training episode ended in depletion.

| Evaluation floor | Completed cases | Depletions | Selected policy trace | Matched reference |
| --- | ---: | ---: | --- | ---: |
| Original | 0/4 | 4/4 | Depleted at tick 21 | 19 ticks |
| Offset cross-aisle | 0/4 | 4/4 | Charged three times, then depleted at tick 22 | 19 ticks |

The dashboard evaluation counts four item-by-charge combinations per floor. The trace column describes one selected case on each floor.

## Reproduce the local batches

Run from the repository root. The consolidated simulator's Python files match the packaged v14 runtime used for this study. Build the runtime, then pass its `dist` path to the study script. Python 3.11 or later is suitable. Use an empty output directory to preserve the original evidence.

```powershell
python scripts/build_hosted_dashboard.py
if ($LASTEXITCODE -ne 0) { throw "Dashboard build failed" }
$script = "docs/report/evidence/2026-12-04/follow-up/run_study.py"
$runtime = "sites/warehouse-rl-lab/dist"
$output = "..\warehouse-report-reproduction"
foreach ($group in "early", "layouts", "fleet", "charging", "packing", "fleet-dqn") {
    python $script $runtime $group --output $output
    if ($LASTEXITCODE -ne 0) { throw "Study group $group failed" }
}
```

The [run program](run_study.py) uses seeds 17, 42, and 73 unless stated otherwise. It freezes each trained policy before evaluation. A row in a training table represents a completed episode or shift. A row in an evaluation table represents one frozen policy trial. A V2–V5 match to the 24,000-tick budget can end partway through a training episode. The last partial episode contributes interaction ticks and learning updates. Its partial ticks are recorded in the run table and its outcomes are excluded from the completed-episode table.

## Evidence by phase

| Phase | Comparison and controls | Downloadable records |
| --- | --- | --- |
| V0 | Same B6–I6 round trip on the static floor, one frozen case per seed. Q-learning, 1,500 episodes per seed. | [Training](early-training.csv), [evaluation](early-evaluation.csv) |
| V1 | Carton and refill for each seed. Wrong-bay wait and empty-dock arrivals checked directly. Q-learning, 1,500 episodes per seed. | [Training](early-training.csv), [evaluation](early-evaluation.csv), [workflow checks](workflow-checks.csv) |
| V2 | Two items × two starting charges. Q-learning with 750 V1 warm-up episodes and 750 target episodes per seed. Additional reward and discount test described below. | [Training](early-training.csv), [evaluation](early-evaluation.csv), [charging traces](charging-traces.csv) |
| V3 | Two items × two starting charges. Q-learning with 750 pack-and-stage warm-up episodes without charge limits. Compare the 750-target-episode protocol with 24,000 target ticks and tick-based exploration. Direct check for premature staging. | [Training](early-training.csv), [evaluation](early-evaluation.csv), [charging traces](charging-traces.csv), [workflow checks](workflow-checks.csv), [fixed-tick runs](packing-fixed-tick-runs.csv), [fixed-tick training](packing-fixed-tick-training.csv), [fixed-tick evaluation](packing-fixed-tick-evaluation.csv) |
| V4 | Tabular Q-learning original-only, DQN original-only, and DQN original plus parallel aisles. Four cases per floor and seed on the original and offset floors. Matched 24,000 ticks per condition and seed with exploration decay scheduled against consumed ticks. | [Run budgets](layout-traffic-runs.csv), [training](layout-traffic-training.csv), [evaluation](layout-traffic-evaluation.csv) |
| V5 | DQN with the full traffic observation and guide versus DQN with the ten peer-traffic inputs zeroed and the traffic-aware guide replaced by the base guide. Input width, traffic mechanics, and 24,000 ticks per condition and seed are fixed. Eight matched cases per seed. | [Run budgets](layout-traffic-runs.csv), [training](layout-traffic-training.csv), [evaluation](layout-traffic-evaluation.csv) |
| V6 | Local PPO trains for 1,500 episodes per seed. Each policy runs one sampled replay with sample index 0 and one greedy replay in each of eight matched cases. The joint route reference is recorded as `optimal_steps`. The additional fleet DQN also trains for 1,500 episodes per seed and is evaluated greedily on the same eight cases. | [PPO training](fleet-training.csv), [paired PPO replay](v6-matched-replay.csv), [DQN training](v6-dqn-training.csv), [DQN replay](v6-dqn-evaluation.csv) |
| V7 | PPO trains for 1,500 80-tick shifts per seed. For each workload, four sampled replays per first-item case and seed produce 24 policy trials. Each row carries its matching deterministic dispatch result. | [PPO training](fleet-training.csv), [paired policy and dispatch shifts](v7-matched-dispatch.csv) |

The V4 offset cross-aisle floor was withheld from training and inspected in the earlier website study. It is an unseen training layout with prior study exposure. The three V4 packages differ in the state representation and, for DQN, guided exploration and progress shaping. The V5 result jointly tests peer inputs and the exploration guide. It measures the combined change on one modeled traffic system.

The V6 learner comparison has a common scenario generator and 1,500 training episodes per seed, with different numbers of environment ticks. For seeds 17, 42, and 73, DQN used 93,209, 70,345, and 94,079 ticks. Local PPO used 38,767, 37,068, and 38,098. Fleet DQN staged both orders in 6/24 greedy replays, with joint successes by seed of 0, 6, and 0. Greedy PPO completed 12/24 and sampled PPO completed 23/24. The PPO mode comparison holds the trained policy fixed and is stronger evidence about action selection than the between-learner comparison.

## V2 reward and discount follow-up

Every condition starts from the same seed-matched default Q-learning warm-up of 750 V1 episodes. The reward or discount intervention starts in V2. Each condition uses 24,000 V2 ticks with the same exploration schedule, alongside the same four frozen item-by-charge cases. Reduce time cost from 0.20 to 0.05 to test whether a smaller explicit waiting penalty helps. Check the discount factor from 0.85 to 0.95 to test whether greater weight on later completion helps. The adoption rule requires more low-charge refill successes, more total successes, and at least as many full-charge successes on the matched development panel. A change to the reward triggers a shortlist check with a SARSA update from the matched table initialization. The original time cost passed the development experiment, so that conditional run was skipped.

| Stage | V2 configuration | All deliveries | Low-charge refill | Minimum-time matches |
| --- | --- | ---: | ---: | ---: |
| Development | Default time cost and discount | 12/12 | 3/3 | 12/12 |
| Development | Lower time cost | 12/12 | 3/3 | 12/12 |
| Development | Higher discount | 6/12 | 1/3 | 1/12 |
| Confirmation | Default time cost and discount | 12/12 | 3/3 | 12/12 |

Confirmation retrained the selected default configuration with independent seeds **101, 137, and 181** and kept the four simulator cases fixed. Each of the six default runs across both panels charged for two ticks on the low-charge refill and completed. The experiments distinguish the fixed-tick protocol from the 750-target-episode protocol. They leave more training exposure and the tick-based exploration schedule as possible contributors to the improvement.

See the [run budgets](charging-refinement-runs.csv), [training episodes](charging-refinement-training.csv), and [frozen evaluations](charging-refinement-evaluation.csv).
