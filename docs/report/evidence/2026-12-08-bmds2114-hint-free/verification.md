# Evidence verification

## Archive and report checks

- Verified byte size and SHA-256 for 340 original CSV and JSON files across eight archives, covering 1,680,329,160 input bytes. The archives occupy 51,520,196 bytes. The public package covers the report's cited run families and runtime checks. [File inventory](file-inventory.csv)
- Recomputed all 144 pass counts and denominators in report §6.4 from frozen CSV rows, and checked that the confirmation scenarios, evaluation seeds, and fit seeds matched across all methods and stages within each phase. The two supplementary learners use the budget stage recorded by the original producer. [Common-screen results](derived/common-screen.csv)
- Recomputed the final and matched control aggregates from the trial rows, including V2's secondary evaluation JSON and V7's per-seed files. [Follow-up results](derived/follow-up.csv)
- Verified the V3–V6 staging snapshot's six simulator files against the runtime source fingerprint for `c3e3e61`. The repository revision supplies the equivalent simulator source for the runtime reproduction.

## Runtime evidence

The native and browser records remain distinct. The V3–V6 batch comparison used CPython 3.13.9 and Pyodide 314.0.8. Each evaluated suite passed all 96 trials. V3 SARSA, V5 Q-learning, and V6 Q-learning matched policy hashes and case records in both runtimes. V4 PPO produced different fitted policies and checkpoints at both seeds. The browser run matched 14 of 32 native case outcome records and all 32 pass flags. Inspect `bmds2114-v3-v6-pyodide-8e449a5c8dc0-reproduction-summary.csv` in the V3 archive and the case-level reproduction JSON in the corresponding phase archives.

The report's prior hosted deployment record identifies Site v31 at `250fba52a035f675e8e6a9ab272d2f9331b3dec4`, deployed on 8 December 2026 at 18:43 Singapore time. The observed checks concern V2 seed 7901 and V7 seed 8443 on their named panels. The later signed-in V4 check at seed 9577 observed the Pyodide checkpoint and 16/16 passes. These are recorded historical checks. See [the study manifest](manifest.json) and report Appendix A for the deployment and simulator identities.

The smoke checks exercise the dashboard and its export workflow. The study tables come from the archived experimental cases.

## Dashboard and unit checks

Run on 9 December 2026 Singapore time at `c3e3e619748eb2e58c47dee70c397757384fcda0`, the simulator and dashboard source in the report PR.

| Check | Command | Result |
| --- | --- | --- |
| Python unit tests | `python -m unittest discover -s tests` | 19 passed |
| Local dashboard | `python scripts/check_dashboard.py --channel msedge` | Passed V0–V7, configuration presets, and fresh evaluations of three saved policies |
| Packaged hosted dashboard | `python scripts/check_dashboard.py --hosted --channel msedge` | Passed the same smoke suite through a local Worker preview |

The verifier exercises the packaged Worker in a local preview. The live Site observations are recorded under runtime evidence.

## Independent review

On 9 December 2026, an independent Codex reviewer reproduced the eight selected phase outcomes, both derived tables, all 144 common-screen cells, and all archive checks. The review required the report and evidence to be published at their linked paths and the verifier to support the documented Python minimum. The final integration puts the files at those paths and uses streaming SHA-256 that runs on Python 3.10. Approval covers the reported simulator panels. The review did not refit the policies or repeat the live-browser recordings.
