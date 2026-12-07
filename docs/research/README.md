# Research Records Status

The files in this folder support the Warehouse RL Lab, but they do not all have the same evidential role. For a future rerun, only the new dated evidence bundle in `docs/report/evidence/` may support its results, figures, tables, or conclusions.

| File | Status | Permitted use in a future report |
| --- | --- | --- |
| [Warehouse_RL_Foundation.md](Warehouse_RL_Foundation.md) | Design baseline | Reuse the research question, phase terms, and intended controls after reviewing them against the frozen source. It is not proof of current behavior. |
| [Warehouse_Environment_Design.md](Warehouse_Environment_Design.md) | Original design rationale | Use as methodology background or revise into a new protocol. Do not reuse proposed settings as if they were current. |
| [Warehouse_Reward_Design_Research.md](Warehouse_Reward_Design_Research.md) | Archived theory and pilot experiments | Use to explain hypotheses and select candidate reward tests. Do not reuse its outcomes as new results. |
| [Warehouse_Algorithm_Comparison.md](Warehouse_Algorithm_Comparison.md) | Archived tuning and comparison record | Use to define candidates, controls, and tuning ranges. Do not reuse its metrics or learner choices as current findings. |
| [Warehouse_Phase_Log.md](Warehouse_Phase_Log.md) | Archived implementation and verification log | Use to identify regression checks and prior decisions. Rerun checks before claiming a current phase is verified. |
| [Warehouse_Phase_Learner_Results.csv](Warehouse_Phase_Learner_Results.csv) | Archived pilot data | Use only as clearly labelled historical comparison data. Do not use it in a new results table. |
| [Episode_Grid_Timing.md](Episode_Grid_Timing.md) | Archived dashboard timing check | Repeat it when the training cadence or renderer changes. |
| [Warehouse_Environment_Roadmap.md](Warehouse_Environment_Roadmap.md) | Historical proposal | Use as background or future-work context. |
| [Reinforcement_Learning_Project_Ideas.md](Reinforcement_Learning_Project_Ideas.md) | Historical project selection | Use as background only. |

Before a rerun, copy [the study protocol template](../report/evidence/STUDY_PROTOCOL_TEMPLATE.md) into the new evidence folder, complete [the study manifest](../report/evidence/STUDY_MANIFEST_TEMPLATE.json), and follow [the report evidence checklist](../report/evidence/REPORT_EVIDENCE_CHECKLIST.md).
