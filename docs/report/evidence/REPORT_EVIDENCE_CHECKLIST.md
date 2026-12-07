# Report Evidence Checklist

Complete this checklist before publishing a report or updating its results, figures, tables, or conclusions.

## Study boundary

- [ ] A dated evidence folder contains a completed `manifest.json` and `protocol.md`.
- [ ] The manifest records one immutable repository commit, tested build identity, evidence cutoff, and all configurations used for the reported runs.
- [ ] The run workspace was clean before evidence collection, or every listed local change is archived and explained.
- [ ] The report states which study ID and evidence cutoff it describes.

## Reproducibility and verification

- [ ] Versioned configuration files reproduce the selected environment, rewards, learner settings, seeds, and evaluation cases.
- [ ] Raw training exports, frozen-policy evaluations, and workflow checks are retained without manual edits.
- [ ] Tables and figures are generated from the study's raw evidence by a recorded command or committed script.
- [ ] Local dashboard smoke checks passed on the frozen source.
- [ ] If the report covers the hosted dashboard, the hosted smoke check, deployment identity, live URL, and live verification time are recorded.

## Report claims

- [ ] Every numerical claim, figure, table, and conclusion points to raw evidence in the same study folder.
- [ ] Comparisons use the protocol's matched seeds, cases, and evaluation rules.
- [ ] Historical material is labelled as pilot, archived, or prior-study context.
- [ ] No archived CSV, replay, figure, or research note is presented as evidence of current behavior.
- [ ] Any source, configuration, or dashboard change that affects a claim has been rerun or the claim has been removed.

## Approval

- [ ] The evidence reviewer completed the manifest sign-off.
- [ ] The report date, evidence cutoff, and deployment information agree.
- [ ] The Markdown source was checked before producing a Word export or published report.
