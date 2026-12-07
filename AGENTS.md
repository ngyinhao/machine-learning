# Project Agent Instructions

## Documentation Layout

- Use `docs/README.md` as the documentation index. Keep the research report and its export assets in `docs/report/` and research and experiment notes in `docs/research/`.

## Dashboard Development

- Keep `main` ready for release. In a Git checkout, do implementation work on a feature branch in a separate worktree. Run each preview on its own port with `python app.py --port 0`.
- Run the local and hosted dashboard smoke checks before deploying dashboard changes or proposing them for `main`. See [the worktree and merge workflow](docs/README.md#worktrees-and-merges).
- Whenever a task changes the hosted dashboard, build from the verified task worktree, deploy to the existing private ChatGPT Site, and verify the live deployment before handing off. Deploy verified local changes even when the GitHub branch is unpublished or unmerged. Follow [the hosted dashboard release steps](docs/README.md#release-the-hosted-dashboard).

## Task Commits and Merges

- When an assigned task is complete and all required checks and report checkpoints have passed, automatically create a commit containing only the assigned task changes and push its feature branch. Do not request separate confirmation to commit or push.
- Before committing, re-check the branch status and staged diff. Do not include unassigned, unexpected, or concurrent-chat changes; stop for user direction if the task cannot be committed independently.
- At handoff, ask only whether to merge the verified feature branch into `main` through a pull request.
- When the user authorizes that merge, an assigned integration owner may create or update the pull request, wait for its required checks, and merge it through the protected-branch workflow. Do not directly push to `main`.
- Before creating or merging the pull request, confirm that no other merge or shared-checkout write is in progress, that the feature branch is up to date with `main`, and that the integration owner has reviewed the proposed merge for conflicts or unexpected changes. Stop for user direction if a required check fails, a conflict appears, a review requirement is unmet, or the change exceeds the assigned scope.
- Automatic commits, pushes, and authorized merges do not authorize deploying or releasing. Obtain or use existing explicit authorization for those actions.

## Report Checkpoint

- At the start of every development task, identify which report sections or results the work could affect. Before closing the task, decide whether to update the Markdown draft or record experiment notes. Briefly state the decision in the handoff.
- Edit `docs/report/Warehouse_RL_Lab_Report.md` as the source of truth for report content. Keep figure assets in `docs/report/figures/` and link them from the Markdown.
- Update the Markdown report when a change affects the research question, warehouse environment, agent or reward design, baselines, training setup, evaluation protocol, results, or conclusions. Explain the reasons for selecting methods, changing rewards, and choosing tuning ranges. Describe the dashboard as a way to visualize and interpret the results.
- At experiment milestones, record what changed, why, the run configuration, and the observed results. Flag figures, tables, or claims that need a fresh run.
- Generate and verify the DOCX only when the user explicitly requests a Word export or the task includes publishing the report in Word. Follow [the export steps](docs/README.md#export-the-report).
- Before publishing the research report, verify the results against the implementation and refresh affected tables and figures.

## Branch Handoff Checkpoint

- At the final handoff, report the commit and push status of the task's feature branch. After a merge, report the status of `main` as well.
- When the feature branch has been verified and pushed, name the branch and ask whether to merge it into `main` through a pull request. Do not separately ask whether to commit or push.
- Skip the merge question if required checks are still pending or failed, the task cannot be committed independently, there is nothing new to merge, or the user asked to keep the work local.
