# Project Agent Instructions

## Documentation Layout

- Use `docs/README.md` as the documentation index. Keep the research report and its export assets in `docs/report/` and research and experiment notes in `docs/research/`.

## Dashboard Development

- Keep `main` ready for release. In a Git checkout, do implementation work on a feature branch in a separate worktree. Run each preview on its own port with `python app.py --port 0`.
- Run the local and hosted dashboard smoke checks before deploying dashboard changes or proposing them for `main`. See [the worktree and merge workflow](docs/README.md#worktrees-and-merges).
- Whenever a task changes the hosted dashboard, build from the verified task worktree, deploy to the existing private ChatGPT Site, and verify the live deployment before handing off. Deploy verified local changes even when the GitHub branch is unpublished or unmerged. Follow [the hosted dashboard release steps](docs/README.md#release-the-hosted-dashboard).

## Report Checkpoint

- At the start of every development task, identify which report sections or results the work could affect. Before closing the task, decide whether to update the Markdown draft or record experiment notes. Briefly state the decision in the handoff.
- Edit `docs/report/Warehouse_RL_Lab_Report.md` as the source of truth for report content. Keep figure assets in `docs/report/figures/` and link them from the Markdown.
- Update the Markdown report when a change affects the research question, warehouse environment, agent or reward design, baselines, training setup, evaluation protocol, results, or conclusions. Explain the reasons for selecting methods, changing rewards, and choosing tuning ranges. Describe the dashboard as a way to visualize and interpret the results.
- At experiment milestones, record what changed, why, the run configuration, and the observed results. Flag figures, tables, or claims that need a fresh run.
- Generate and verify the DOCX only when the user explicitly requests a Word export or the task includes publishing the report in Word. Follow [the export steps](docs/README.md#export-the-report).
- Before publishing the research report, verify the results against the implementation and refresh affected tables and figures.

## Branch Push Checkpoint

- At the final handoff, check whether the task's feature branch has unpublished work, including uncommitted task changes or commits that have yet to be pushed.
- When the task is complete and required checks have passed, name the branch and ask whether to push it. If the task changes still need a commit, ask whether to commit and push them. Use any authorization the user has already given.
- Skip the push question if work or required checks are still pending, a required check failed, there is nothing new to publish, or the user asked to keep the work local.
