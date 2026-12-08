# BMDS2114 adaptive operational study

The study froze the foundation-aligned simulator on December 8, 2026. It compares Q-learning, SARSA, DQN, and PPO across V0–V7. The base Git commit and exact byte hashes of the experiment sources appear in the [manifest](manifest.json). The adaptive runner was added over that base during evidence collection. Earlier fixed-budget and short diagnostic probes informed the design. This evidence bundle contains the adaptive study only.

## Design and acceptance

The phase-specific first-rung budgets are 160, 240, 230, 250, 300, 320, 160, and 96 episodes. The first three study stages match all candidates by episode budget, policy seed, and environment phase. Proposed curricula and failure-driven extensions can change the training distribution and budget, and their settings are saved with each variant. Development uses seeds 4103, 4127, and 4153. Confirmation uses 5303, 5309, 5323, 5333, 5347, 5351, 5381, and 5387. The exact experiment cases and evaluation seed rule are recorded by phase.

For V0–V6, a trial passes on completion of the required mission with zero battery depletion, invalid moves, and stalled traffic ticks. For V7, the acceptance level is at least four deliveries in 80 ticks with zero depletion and stalls. Four deliveries matches the observed scripted-dispatch level in the original paced and burst workloads. Shift backlog and cycle time remain explicit results. Within a phase, rank pass count first, then delivered orders, battery failures, time, energy, and denied movements. Failed missions take the phase horizon in the time ranking. An exact tie follows the runner’s candidate order. The winner is the observed leader within the frozen candidates.

The runner tests default learner settings, tests two reward alternatives on the provisional leader, checks the selected reward across the shortlist, and tests two one-parameter alternatives for each learner. Operational variants then test one or more of scenario curricula, waypoint preferences, jointly admissible moves, and charging reserve. These variants are comparisons of complete configurations. A learned policy with a route or traffic overlay has access to additional execution logic. Guidance can change an action relative to the frozen native action and is recorded in the trial exports. A supplemental check executes the waypoint rule alone in V2–V5 and scripted dispatch with the winner’s charging reserve in V7. These rule controls run once per distinct case and do not have training seeds.

The study uses local Python training and fixed greedy replays. The browser smoke command was `python -B scripts/check_dashboard.py --channel msedge` and passed for all phases, configuration presets, and saved-policy evaluation. The hosted dashboard is outside the evidence scope. This bundle verifies simulator results and does not record course-submission or publication approval.

## Reproduction

Run a phase from the repository root with an unused label. Repeat by substituting `v1` through `v7`.

```powershell
python -B scripts/run_bmds2114_operational_study.py --phase v0 --label bmds2114-reproduction --output-dir C:/Dev/machine-learning/download.csv
```

Each phase archive preserves its manifest, run settings, training episodes, frozen trials, and selection summary. Original uncompressed outputs are also in the project `download.csv` directory. Use a phase and `training_id` to identify repeated uses of the same trained policy. Compare policies using the raw trial rows and count seed-level fits as replicates. The CSV includes fit wall-clock times measured while phases ran in parallel, so those times depend on contention.

The report tables and matplotlib figure can be regenerated from the complete raw exports with the following command. The evidence builder audits the conclusions against each raw phase file before writing them.

```powershell
python -B docs/report/evidence/2026-12-08-bmds2114-operational/build_evidence.py C:/Dev/machine-learning/download.csv
```
