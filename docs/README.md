# Warehouse RL Lab

A research project on how reinforcement learning helps warehouse robots fulfill orders reliably and efficiently as workflows grow more complex. The dashboard visualizes training outcomes, operational costs, and route decisions.

## Documentation

- **Research report** — [archived December 2026 Markdown report](report/Warehouse_RL_Lab_Report.md), [study evidence registry](report/evidence/README.md), and [previous Word export](report/Warehouse_RL_Lab_Report_Pandoc.docx).
- **Product and dashboard** — [product brief](PRODUCT.md) and [dashboard design](DESIGN.md).
- **Research and experiments** — [research-record status](research/README.md), [project ideas](research/Reinforcement_Learning_Project_Ideas.md), [warehouse environment and experiment plan](research/Warehouse_Environment_Design.md), [reward-design research](research/Warehouse_Reward_Design_Research.md), [algorithm comparison](research/Warehouse_Algorithm_Comparison.md), and [learner tuning record](research/Warehouse_Algorithm_Comparison.md#learner-tuning-record).
- **Warehouse expansion** — [project foundation](research/Warehouse_RL_Foundation.md), [environment and training roadmap](research/Warehouse_Environment_Roadmap.md), and [phase implementation, results and review checks](research/Warehouse_Phase_Log.md).
- **Dashboard verification** — [episode grid timing check](research/Episode_Grid_Timing.md).

## Evidence and report lifecycle

The December 2026 report and its evidence folders are an **archived pilot study**. They explain and preserve the results for the simulator releases recorded in their provenance notes. They do not prove the behavior of a later dashboard, a later simulator configuration, or a future rerun.

For a new report:

1. Create a new dated folder under `docs/report/evidence/` using the [study protocol template](report/evidence/STUDY_PROTOCOL_TEMPLATE.md) and [manifest template](report/evidence/STUDY_MANIFEST_TEMPLATE.json).
2. Freeze the source commit, build, environment rules, reward weights, learner settings, seeds, and evaluation cases before collecting results. Store configurations in the new evidence folder; browser-local saved configurations are not sufficient evidence.
3. Save raw training exports, frozen-policy evaluations, workflow checks, and the commands that generated them. Generate figures and tables from those raw files.
4. Record local and hosted smoke-check results and, when the hosted dashboard is used, the deployed Site source commit, release/version, URL, and verification time.
5. Use only that new evidence folder for the new report's results, figures, tables, and conclusions. Prior evidence may appear only as explicitly labelled historical or pilot context.

Before publishing, complete [the report evidence checklist](report/evidence/REPORT_EVIDENCE_CHECKLIST.md). A current-behavior claim without a matching frozen manifest and raw evidence is incomplete.

## Export the report

Routine report edits go in `docs/report/Warehouse_RL_Lab_Report.md` and its linked figures in `docs/report/figures/`. The saved Word export may lag behind the draft. Generate a fresh DOCX when someone requests a Word copy or when publishing the report in Word.

Pandoc uses `docs/report/Warehouse_RL_Report_Reference.docx` for Word formatting. With Pandoc on `PATH`, run this from the repository root.

```sh
pandoc --defaults=docs/report/pandoc-report.yaml
```

The command generates `docs/report/Warehouse_RL_Lab_Report_Pandoc.docx`. Before handing off the export, refresh the table of contents in Word to update page numbers and check the document layout and table of contents.

## Hosted dashboard

The dashboard opens in **Factory Display**. With no saved run selected, the homepage repeats the recorded V7 reference shift. Use the Factory Studio panel to select a phase or open **Live Sandbox** when available in V7. The top bar links to **Phase Guide**, **Train**, and **Saved Runs**. Use **Train** to run the Python training engine in a browser worker. Each tab has its own active training run. When training finishes, use **Keep this result** to save the run by name.

**Saved Runs** shows the configuration, simulator fingerprint, learning curve, and captured policy evaluation. Open a new saved run in Studio to start a fresh evaluation using its frozen policy. Choose an evaluation scenario or a sampled fleet trial where available. Each live evaluation ends with its outcome on screen. Older saved runs open their recorded replay. After publication on [Warehouse RL Lab on ChatGPT Sites](https://warehouse-rl-lab.teamngnew-6178.chatgpt.site), sign in with the same ChatGPT account to open saved runs on another device. The Site indexes runs in D1 and keeps their full archives in R2. In-progress training lives in its original tab. **Saved configurations** are stored in the browser profile.

On the hosted dashboard, use **Publish run** when reviewing one of your saved runs, or **Publish all my runs** to publish your current library. Visitors can browse **Public runs** or open a run's direct public link to see the results and recorded replay. **Train with these settings** opens a new training configuration for review, including the study panel if the run saved one. Run notes stay in the owner's archive, and new saves are private. Use **Unpublish run** to remove a run from the public library and revoke its current link.

For a published V7 run with a saved policy, choose **Allow Live Sandbox** to let Site visitors load its checkpoint from the sandbox's **Public runs** picker. Checkpoint sharing is off by default, including for runs published before this control was added. **Disable Live Sandbox** or **Unpublish run** stops future downloads of the checkpoint through the public link.

Run `python scripts/build_hosted_dashboard.py` to build the Worker and database migrations into `sites/warehouse-rl-lab/worker-dist`. The hosted URL serves the published version until a new version is deployed.

## Run a local preview

From the project root, run `python app.py` and open `http://127.0.0.1:8765` in a browser. Python 3.10 or newer is required. Local saves use `sites/warehouse-rl-lab/local-runs.sqlite3` in that checkout. Pass `--runs-db` to open a different local database.

The server loads the dashboard files at startup. After updating the checkout, save any training results you need, stop that checkout’s server with `Ctrl+C`, and start it again. If you don’t know which process owns the port, use `python app.py --port 0` and open the free address it prints.

## Worktrees and merges

Use the published Site for the demo. Start each task from the shared `main` branch in its own checkout. Run these commands from the Git repository.

```sh
git fetch origin
git worktree add -b feature/dashboard-change ../machine-learning-dashboard-change origin/main
cd ../machine-learning-dashboard-change
python app.py --port 0
```

Use the printed address for that worktree. Each process has its own training state. To run the same browser check as CI from the worktree, run the following commands in your Python environment:

```sh
python -m pip install -r scripts/dashboard-check-requirements.txt
python -m playwright install chromium
python scripts/check_dashboard.py
python scripts/check_dashboard.py --hosted
```

Each check starts a separate server on a free port and exercises warehouse environments V0 through V7. The browser checks include Q-learning and PPO training and replay, delayed DQN grid playback, reward settings, and saved configurations. They also save two runs and verify playback from a fresh browser context. The hosted check requires Node.js 24 and runs the built Worker with local storage bindings and simulated sign-in. The checks shut down their servers when finished. On Windows with Microsoft Edge installed, add `--channel msedge` to both checks and skip the Chromium download.

Push feature branches and open pull requests to `main`. GitHub Actions runs the `Dashboard smoke` job on those pull requests. The branch protection rule requires that check to pass on an up-to-date branch before merging, including for repository admins.

## Release the hosted dashboard

Publish to the existing Warehouse RL Lab Site whenever a task changes the hosted dashboard. A verified local worktree can be deployed before its branch is committed, pushed, or merged on GitHub.

1. Run both dashboard smoke checks from the task worktree. Use the Worker and migrations the hosted smoke check builds in `sites/warehouse-rl-lab/worker-dist`.
2. Update the existing Site's separate source repository with the verified Worker under `dist` and the migrations under both `drizzle` and `dist/drizzle`. The Sites packaging helper copies root `drizzle` into `dist/.openai/drizzle`, where the publisher finds new migrations. Check that the release archive includes any new SQL files there. Keep the existing Site ID, remove the static hosting setting, and bind D1 as `RUNS_DB` and R2 as `RUN_ARCHIVES` in the hosting manifest. Commit and push the Site source so ChatGPT Sites can deploy the exact build. Save and deploy that version with the existing access settings.
3. Verify the deployment and reopen two saved sample runs from a separate signed-in browser profile. Record the task branch and base commit, whether the build includes uncommitted changes, the Site source commit, the live version, and the URL.

## Watch a training run

1. Open **Configure** to select an **Environment** from V0 to V7, choose a learner, and adjust **Reward weights** and **Advanced hyperparameters**. The default run trains Q-learning to deliver the loaded V0 parcel to the dock on the static floor. From V2 onward, standard runs start with a full 50-unit battery per AMR. Select **Charging trial · 12 units** in V2–V6 to test a lower starting charge for the learning robots. In V4, **Preview floor** shows the original floor, parallel aisles, and offset cross-aisle.
2. Use **Saved configurations** to name a setup and save it for the selected phase. Load it to restore the training settings, reward weights, learner hyperparameters, and grid sampling for the next run. Saved setups stay in the browser profile for that dashboard address.
3. Start training from the top bar. The main panel follows the latest recorded trace until the first route map group is ready. Scrub or pause the trace to hold the current view. **Tick reward** shows the current transition’s reward. **Cumulative reward** sums the rewards through the displayed tick. **Show latest** resumes following the training trace.
4. **Route maps** shows the nine most recent sampled episodes by default. Select a map to open its full-size replay, then use **Back to route maps** to return to the same group. **Latest episode** opens the most recent recorded trace. The grid samples every 10 episodes and refreshes the group every 100 episodes and at the end of training. **Pause grid** holds the current group, and the final group plays once. **Grid sampling** settings apply to the next run.
5. Pause or finish training to use **Replay policy**. **Policy evaluation** summarizes the frozen policy and **Policy replay** in Configure sets the evaluation floor or fleet scenario. Use the controls under the map to switch between the loaded policy replay and its reference route. Both titles name the same scenario.
6. Download the training CSV to compare runs. It records applied reward weights, run settings, per-episode outcomes, and reward totals by component.

The completion rate and mean return show the latest 25 training episodes, or all available episodes if fewer have completed. Episode return is the undiscounted sum of recorded rewards.

## Training methods

- **Value-based** learners include tabular Q-learning, SARSA, and a Deep Q-Network (DQN). All three use the displayed ε-greedy exploration schedule.
- **Hybrid** Proximal Policy Optimization (PPO) learns a policy and a value estimate, samples from the learned action probabilities during training, and applies multiple updates per episode using a clipped policy objective.

The dashboard shows `N/A` and the CSV leaves ε blank for methods without ε-greedy exploration.

All four dashboard learners are available in V0–V7. Every new run starts with a fresh policy and learns from the environment's event rewards. Each learner receives task state and legal actions. V6 and V7 use local observations and the team reward. Reference routes remain available for replay and comparison. Training CSVs identify this setup with `training_protocol=scratch`. The [phase log](research/Warehouse_Phase_Log.md) records earlier pilots.

## Warehouse simulator

- V0 uses a 10 × 10 grid, an automatic delivery dock, a required return leg, and a 100-tick horizon. All phases use four directions plus wait.
- V1–V4 introduce item pickup, charging, packing, and additional floor plans. V5 introduces scripted replenishment traffic. V6 and V7 resolve movement conflicts and record denied moves and stalls as learning AMRs share aisles and stations.
- Each environment defines the events that earn completion credit or incur costs. Training, frozen-policy replay, and scored references use the weights saved at the start of the run. Historical forklift patrol results are preserved in the [reward research record](research/Warehouse_Reward_Design_Research.md).

For scripted runs, pass `reward_weights` with any of `delivery_reward`, `time_cost`, `energy_cost`, `blocked_cost`, or `failure_cost` set to a number from 0 to 1,000. The optional `pickup_reward` (V1–V7) and `packing_reward` (V3–V7) credit each completed event once per order and default to zero. These fields are also available under **Configure → Reward weights**.

To retrain a saved run, open it in **Saved Runs** and choose **Reproduce study run**. Review the imported settings in **Configure**, then click **Start training**. If you evaluated a study panel before saving the run, the import also selects that panel. Compatible settings from older simulator versions load with a warning that results may differ.

To reproduce a study fit from a runs CSV, paste its `config_json` value into **Configure → Reproduce a study run**, load it, and start training. Open **Study evaluation** when training ends and confirm the case panel specified by the manifest. An initial confirmation run uses **Initial confirmation** and a manifest with `replication: true` uses **Replication confirmation**. Check the matched per-case results with **Download study results**, then repeat for the other seeds.

The local dashboard keeps one active training run in server memory. Download the CSV before replacing that run or shutting down the server.

`warehouse.py` owns transitions, reward calculation, and episode execution. `agents.py` implements the training methods. `dashboard_api.py` manages training sessions for both the local and hosted dashboards. The `web` folder contains the interactive floor plan and charts.
