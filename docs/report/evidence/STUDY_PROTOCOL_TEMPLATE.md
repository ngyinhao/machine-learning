# Study Protocol Template

Copy this file into a new dated evidence folder before collecting results. Complete the open fields, review the protocol, then set the corresponding `manifest.json` status to `running`. Changes after data collection starts require a dated amendment that explains the reason, affected runs, and whether earlier evidence remains comparable.

## Study identity

- **Study ID:** `YYYY-MM-DD-short-study-name`
- **Owner:**
- **Started (Singapore time):**
- **Evidence cutoff (Singapore time):**
- **Purpose and research question:**

## Frozen source and release

- **Repository commit:**
- **Branch:**
- **Working tree clean before runs:** Yes / No
- **Build command:**
- **Build artifact and checksum:**
- **Local dashboard URL and verification time:**
- **Hosted dashboard URL, Site source commit, release/version, and verification time:** Not applicable / record values

Do not collect report evidence from a dashboard build that differs from this record. If code, generated assets, environment rules, reward calculation, learner implementation, or default settings change, start a new study folder or record an approved amendment and rerun every affected comparison.

## Frozen configuration

- **Environment versions and layouts:**
- **Algorithms and action-selection mode:**
- **Reward weights:**
- **Hyperparameters:**
- **Training budgets and stopping rules:**
- **Training seeds:**
- **Evaluation seeds or fixed cases:**
- **Route or dispatch reference:**
- **Configuration files stored in `config/`:**

Export every browser configuration to a versioned file in `config/`. Browser local storage is a convenience only; it is not a reproducible source.

## Evaluation plan

- **Primary outcome:**
- **Secondary outcomes:**
- **Failure definitions:**
- **Matched comparison conditions:**
- **Number of independent runs:**
- **Frozen-policy evaluation cases:**
- **Workflow checks and trace reviews:**

## Evidence outputs

| Artifact | Required location | Generation rule |
| --- | --- | --- |
| Raw training exports | `raw/training/` | Preserve unedited CSV exports. |
| Frozen evaluations | `raw/evaluation/` | Include one row per seed and evaluation case. |
| Workflow and replay checks | `raw/verification/` | Record the scenario, expected outcome, and observed result. |
| Configurations | `config/` | Save every setting used to create report evidence. |
| Derived tables and figures | `derived/` | Generate from raw evidence with a committed script or documented command. |

## Amendments

| Date and time (SGT) | Change | Reason | Affected data | Rerun required? |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |

