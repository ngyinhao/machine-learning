# BMDS2114 hint-free warehouse study

This evidence supports [Learning to Fulfill Warehouse Orders](../../Warehouse_RL_Lab_Report.md). The study cutoff was 8 December 2026 at 22:11:14 Singapore time. See the [protocol](protocol.md), [manifest](manifest.json), [verification record](verification.md), and [file inventory](file-inventory.csv).

The report contains the comparison tables and representative cases. The archives preserve the original filenames and bytes for the run families and case checks cited in the report. They are grouped by phase so readers can retrieve one set of records at a time.

| Report sections | Evidence | Contents |
| --- | --- | --- |
| §§5.3 and 6.2 | [Common screen](raw/common-screen.tar.xz) · [Recomputed results](derived/common-screen.csv) | Default, reward-only, and tuned comparisons for all six methods. The four shortlisted methods and two budget-only companion methods retain their original exports. |
| §§6.3, 7.1 and Appendices A–C | [V1](raw/v1.tar.xz) · [V2](raw/v2.tar.xz) · [V3](raw/v3.tar.xz) · [V4](raw/v4.tar.xz) · [V5](raw/v5.tar.xz) · [V6](raw/v6.tar.xz) · [V7](raw/v7.tar.xz) · [Recomputed results](derived/follow-up.csv) | Course-phase studies, including unsuccessful controls, selected fits, and supporting experiments. V0's selected fits are in the common screen. The V7 archive contains the paired dispatch comparison. |
| Appendix D | [Reproduction summary in V3](raw/v3.tar.xz) | Cross-phase reproduction summary and workflow records. Per-seed browser import and evaluation JSON files sit in the corresponding phase archives. The protocol identifies the corresponding repository source. |

Within a source archive, `config/` contains the manifests and fit records. `raw/training/` contains episode logs. `raw/evaluation/` contains frozen case rows and development measurements. `raw/verification/` contains reproduction JSON, workflow checks, and paired references. `raw/summaries/` contains the original aggregate exports. See `file-inventory.csv` for the exact archive and member path for each file, and its byte size and SHA-256.

Run the verifier from the study folder with Python 3.10 or later. It checks all archive members against the inventory, rebuilds both derived CSVs from frozen cases, and compares the 144 pass counts and denominators in report §6.2. The original verification record refers to the initial screen by its former section number, §6.4.

```sh
python regenerate.py --verify --report ../../Warehouse_RL_Lab_Report.md
```

Archives can be read without expanding the full package. For example, use `tar -tf raw/v7.tar.xz` to list members, or `tar -xOf raw/v7.tar.xz raw/verification/bmds2114-v7-checkpoints-20261208-reproduce-replication-seed-8443.json` to print a dashboard reproduction configuration.

Earlier pilots from 1–4 December remain in the [historical evidence index](../README.md#archived-study-evidence). The public evidence package uses an allowlist of report evidence. Local staging source, uncited explorations, pre-scratch exports, and the private saved-run inventory are outside that allowlist.
