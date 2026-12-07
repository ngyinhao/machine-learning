# Warehouse RL Lab Report Evidence

> Historical evidence: these files were captured before the December 7, 2026 foundation-alignment cutover. They use the previous V0 round trip and phase-specific battery capacities, so they document the earlier simulator rather than validating the current one-way V0 and 50-unit V2–V7 configuration.

These files were collected for the [Warehouse RL Lab research report](../Warehouse_RL_Lab_Report.md). The dated folders contain website training exports, browser replay notes, and controlled follow-up experiments run against the packaged simulator.

## Evidence status

The dated folders below are **archived pilot-study evidence** for the [4 December 2026 report](../Warehouse_RL_Lab_Report.md). They are immutable evidence for the simulator releases recorded in each folder. They must not be used as the result source for a later dashboard release or a future rerun unless the new report explicitly identifies them as historical comparison data.

Create each new study in its own dated folder, for example `YYYY-MM-DD-study-name/`, with:

- `manifest.json` copied from [the study manifest template](STUDY_MANIFEST_TEMPLATE.json), completed before the run.
- `protocol.md` copied from [the study protocol template](STUDY_PROTOCOL_TEMPLATE.md), including frozen settings and evaluation cases.
- `config/` for versioned run configurations; `raw/` for unedited exports; and `derived/` for reproducible figures and tables.
- `verification.md` recording the local and hosted dashboard checks, as applicable.

Use [the report evidence checklist](REPORT_EVIDENCE_CHECKLIST.md) before a report claims that it describes current behavior.

## Archived study evidence

These files were collected for the archived December 2026 report. The dated folders contain website training exports, browser replay notes, and controlled follow-up experiments run against the packaged simulator.

## 1 December 2026

The individual CSVs are the seven original V0–V2 website exports.

| Phase | Original website exports | Replay and reference |
| --- | --- | --- |
| V0 navigation | [Seed 17](2026-12-01/V0/seed-17.csv), [seed 42](2026-12-01/V0/seed-42.csv), [seed 73](2026-12-01/V0/seed-73.csv) | [Round trip](2026-12-01/replay-observations.md#v0-navigation) |
| V1 stocked racks | [Seed 17](2026-12-01/V1/seed-17.csv), [seed 42](2026-12-01/V1/seed-42.csv), [seed 73](2026-12-01/V1/seed-73.csv) | [Carton and refill](2026-12-01/replay-observations.md#v1-stocked-racks) |
| V2 charging dock | [Seed 42](2026-12-01/V2/seed-42.csv) | [Full and low charge](2026-12-01/replay-observations.md#v2-charging-dock) |

## 4 December 2026

The six CSVs are original **Download CSV** exports renamed by phase and condition. They contain training episodes, applied settings, operational measures, and reward components. Each uses training seed 42. The independent [replay and reference record](2026-12-04/replay-observations.md) records the dashboard’s frozen-policy results and selected reference traces.

| Phase | Original website exports | Replay and reference |
| --- | --- | --- |
| V3 pack and stage | [Q-learning](2026-12-04/v3-q-learning-seed-42.csv) | [Full and low charge](2026-12-04/replay-observations.md#v3-pack-and-stage) |
| V4 multiple layouts | [Original only](2026-12-04/v4-dqn-original-seed-42.csv), [original and parallel aisles](2026-12-04/v4-dqn-mixed-seed-42.csv) | [Original and held-out floors](2026-12-04/replay-observations.md#v4-multiple-layouts) |
| V5 shared aisles | [DQN](2026-12-04/v5-dqn-seed-42.csv) | [Scripted replenishment traffic](2026-12-04/replay-observations.md#v5-shared-aisles) |
| V6 two learning robots | [Local PPO](2026-12-04/v6-ppo-seed-42.csv) | [Sampled and greedy](2026-12-04/replay-observations.md#v6-two-learning-robots) |
| V7 continuous fulfillment | [Local PPO](2026-12-04/v7-ppo-seed-42.csv) | [Paced and burst shifts](2026-12-04/replay-observations.md#v7-continuous-fulfillment) |

## Controlled follow-up on 4 December 2026

The [follow-up record](2026-12-04/follow-up/README.md) identifies the hosted release used for an additional live V4 test and the packaged release used for the controlled batches. It links the run program, training logs, frozen evaluations, and direct workflow checks for V0–V7. It also records the fresh V2 reward-weight and discount-factor tests and the separate confirmation seeds.
