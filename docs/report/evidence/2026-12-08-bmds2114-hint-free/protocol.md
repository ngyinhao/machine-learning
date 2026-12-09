# Study protocol and collection record

The study asked which scratch-trained warehouse policies cleared the required operational checks across V0–V7, and which had lower time and energy costs among otherwise matched candidates. The evidence cutoff was 8 December 2026 at 22:11:14 Singapore time. This record was assembled from the original run manifests, configurations, frozen-trial rows, and reproduction checks after collection.

## Fitting and selection

The four shortlisted implementations were Q-learning, SARSA, DQN, and PPO. Each phase used fresh policies with legal actions, phase observations, and event-based rewards. The common screen nominated a leader using development results. Reward screening used that learner's fixed settings. The selected reward was then applied to all four defaults, and each learner's settings were tuned with that reward fixed. The companion implementation tested REINFORCE and the site's A2C-related Actor–Critic using the same simulator, seeds, cases, and rules. It compared 180, 360, and 540 episodes on development and retained the packaged learner coefficients. Common development seeds were 6101 and 6113. Common confirmation seeds were 7103 and 7109. The default budget was 180 episodes.

The initial screening results appear in report §6.2. The later searches targeted the observed failure in each phase. The phase-specific budgets, algorithms, cases, development amendments, frozen settings, and software differences are recorded in report §6.3 and Appendix A. Each training seed represents one independent fit. The cases within a seed share that fitted policy. V7's two final panels reuse two independently fitted policies. Development-selected checkpoints use the development objective recorded in the relevant configuration and manifest. Where a case matrix had already been examined, a later repeat on fresh training seeds measures seed replication on that matrix.

## Acceptance and ranking

For V0–V6, require mission completion with zero depletions, blocked moves, and stall ticks. V6 requires both orders in the same trial. V7 requires at least four staged orders within 80 ticks and the same zero-incident checks. An isolated resolver denial is counted independently. A policy clears a panel when every trial passes.

Rank by mean pass indicator, mean orders completed, fewer depletions, lower ranking time, lower energy, and fewer movement denials. Mission failures receive a ranking cost of 101 ticks. The V7 ranking time is the mean cycle time of staged orders, or 80 ticks when none finish. Keep ties under the complete ordering. Preserve the case IDs, evaluation seeds, and scenarios when assessing a match.

## Reproduction

1. Use each archived `*-manifest.json` and `*-runs.csv` to identify the simulator, candidate configuration, training seed, and policy hash. The fit records contain `config_json` and the trial rows contain `scenario_json` and per-case `evaluation_seed`. V7 also has per-fit manifests. Consult [Appendix A](../../Warehouse_RL_Lab_Report.md#appendix-a--run-settings-and-provenance) for the family and panel for each phase.
2. For the original shortlist screen, the executable checked in at `5c861bb6b6685bf288ac20ccdcd79adcc4eb280d` uses the same simulator fingerprint and supports the common 180-episode, two-seed protocol. A compatible V0/V1 rerun from that revision and an existing output directory uses the command below. The original common-screen runner hash differs from the checked-in runner hash. Consult the original trial and fit files when comparing results.
3. For the V7 checkpoint round, run the second command from `7b03f55b0bccc14d4e0f4382d2844cb6dda57669`. The report's V7 per-fit manifests record that revision's simulator fingerprint and the LF runner SHA-256.
4. For the selected final V2 and V7 policies and the V3–V6 browser checks, extract the phase's `*-reproduce-*.json`. In the dashboard with the recorded simulator fingerprint, import it under **Configure → Reproduce a study run**, train, then evaluate the frozen policy on the imported panel. Use the runtime-specific JSON for V3–V6. CPython and Pyodide have separate V4 PPO checkpoints and policy hashes. The six simulator files at `c3e3e619748eb2e58c47dee70c397757384fcda0` have the same fingerprint as the captured V3–V6 staging snapshot. Start the local CPython dashboard at that revision with `python app.py --port 0`, or use the packaged browser build for Pyodide.
5. Run `python regenerate.py --verify --report ../../Warehouse_RL_Lab_Report.md` from this evidence module to reproduce the published aggregates from the frozen trial records without refitting. Runtime and source coverage are documented in the [verification record](verification.md).

```sh
python scripts/run_scratch_study.py --phase v0 v1 --seeds 2 --episodes 180 --label replay-v0-v1 --output study-rerun
python scripts/run_scratch_study.py --phase v7 --seeds 2 --episodes 12000 --checkpoint-diagnostic --label replay-v7-checkpoints --output study-rerun
```

The phase diagnostics ran against several simulator fingerprints and, for some families, against in-progress source states. Preserve the fingerprints and any recorded `git_base` value when using those records. A base commit identifies the checked-out baseline of a run. An exact simulator match requires the recorded hash.
