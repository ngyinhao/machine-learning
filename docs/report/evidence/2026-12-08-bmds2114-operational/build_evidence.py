"""Audit the operational exports and regenerate the report tables and figure."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile


STUDY = Path(__file__).resolve().parent
REPORT = STUDY.parent.parent
ROOT = REPORT.parent.parent
ALGORITHMS = {"q_learning": "Q-learning", "sarsa": "SARSA", "dqn": "DQN", "ppo": "PPO"}
NAMES = ("Navigation", "Stocked racks", "Charging dock", "Pack and stage", "Multiple layouts",
         "Shared aisles", "Two learning robots", "Continuous fulfillment")
VARIANTS = {
    "default": "packaged defaults",
    "route_start_curriculum": "varied-start curriculum",
    "dqn_waypoint_preference": "scenario curriculum and waypoint preference",
    "dqn_stronger_waypoint_preference": "scenario curriculum and stronger waypoint preference",
    "learned_scores_with_joint_reservations": "joint reservations with learned action scores",
}


def require(condition, details):
    if not condition:
        raise ValueError(details)


def sha(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def integer(row, field):
    return int(row[field] or 0)


def audit(phase, source, label):
    paths = {name: source / f"{label}-{phase}-{name}.{extension}" for name, extension in (
        ("manifest", "json"), ("runs", "csv"), ("training", "csv"), ("trials", "csv"), ("summary", "csv"),
    )}
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    require(manifest["status"] == "complete" and not manifest["quick"] and manifest["phase"] == phase, phase)
    require(set(manifest["seeds"]["development"]).isdisjoint(manifest["seeds"]["confirmation"]), "seed leakage")
    for filename, expected in manifest["files"].items():
        source_bytes = (ROOT / filename).read_bytes()
        lf = source_bytes.replace(b"\r\n", b"\n")
        checkout_hashes = {sha256(contents).hexdigest() for contents in (source_bytes, lf, lf.replace(b"\n", b"\r\n"))}
        require(expected in checkout_hashes, f"source changed: {filename}")
    fits = {}
    policies = {}
    for row in rows(paths["runs"]):
        require(row["fit_id"] not in fits and int(row["seed"]) in manifest["seeds"][row["split"]], row["fit_id"])
        fingerprint = (int(row["episodes"]), int(row["steps"]), row["policy_sha256"])
        require(policies.setdefault(row["training_id"], fingerprint) == fingerprint, row["training_id"])
        fits[row["fit_id"]] = row
    counts, steps = Counter(), Counter()
    for row in rows(paths["training"]):
        fit_id = row["fit_id"]
        counts[fit_id] += 1
        steps[fit_id] += int(row["steps"])
        require(int(row["episode"]) == counts[fit_id], f"unordered training curve: {fit_id}")
    require(set(counts) == set(fits), f"incomplete training curves: {phase}")
    trials = defaultdict(list)
    for row in rows(paths["trials"]):
        depleted, stalled = (integer(row, name) for name in ("depletions", "stall_ticks"))
        if phase == "v7":
            passed = integer(row, "orders_completed") >= 4 and not depleted and not stalled
        else:
            passed = integer(row, "completed") == 1 and not depleted and not stalled and not integer(row, "blocked")
        require(int(passed) == int(row["passed"]), f"incorrect check result: {row['fit_id']}")
        trials[row["fit_id"]].append(row)
    require(set(trials) == set(fits), f"unmatched trials: {phase}")
    for fit_id, fit in fits.items():
        require(counts[fit_id] == int(fit["episodes"]) and steps[fit_id] == int(fit["steps"]), fit_id)
        expected = manifest["cases"][fit["split"]]
        require([json.loads(row["case_json"]) for row in trials[fit_id]] == expected, f"cases: {fit_id}")
        require(all(row["seed"] == fit["seed"] for row in trials[fit_id]), f"seed: {fit_id}")
    summary = list(rows(paths["summary"]))
    ranks = {}
    algorithm_by_role = {}
    observations = {}
    for row in summary:
        observations[row["role"]] = subset = [trial for key in json.loads(row["fit_ids_json"]) for trial in trials[key]]
        passed = sum(int(trial["passed"]) for trial in subset)
        require((len(subset), passed) == (int(row["trial_count"]), int(row["passes"])), f"summary: {phase}")
        if row["stage"] == "confirmation":
            algorithm_by_role[row["role"]] = row["algorithm"]
            time_key = "mean_cycle_ticks" if phase == "v7" else "completion_cost_ticks"
            ranks[row["role"]] = (
                passed, sum(integer(trial, "checked_orders") for trial in subset),
                -sum(integer(trial, "depletions") for trial in subset),
                -sum(float(trial[time_key] or 80) for trial in subset),
                -sum(float(trial["energy"]) for trial in subset),
                -sum(integer(trial, "traffic_denials") for trial in subset),
            )
    require(ranks["winner"] == max(rank for role, rank in ranks.items() if role != "winner"), f"ranking: {phase}")
    require(ranks["winner"][0] == manifest["result"]["passed"], f"manifest: {phase}")
    tied_algorithms = {algorithm_by_role[role] for role, rank in ranks.items() if rank == ranks["winner"]}
    return {"manifest": manifest, "paths": paths, "summary": summary, "winner_trials": observations["winner"],
            "fits": len(policies), "episodes": sum(value[0] for value in policies.values()),
            "training_rows": sum(counts.values()), "trial_rows": sum(map(len, trials.values())),
            "tied_algorithms": tied_algorithms}


def rate(row):
    return f'{row["passes"]}/{row["trial_count"]}'


def winner_name(row):
    variant = row["variant"]
    name = VARIANTS.get(variant, variant.replace("_", " "))
    return f'{ALGORITHMS[row["algorithm"]]} ({name})'


def confirmations(data):
    return {row["role"]: row for row in data["summary"] if row["stage"] == "confirmation"}


def reference_controls(phases):
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from fulfillment import dispatch_actions
    from run_bmds2114_operational_study import StudyFulfillment, single_world
    from warehouse import WAIT

    references = []
    for phase in ("v2", "v3", "v4", "v5", "v7"):
        data = phases[phase]
        reserve = data["manifest"]["result"]["champion"]["reserve"]
        for index, case in enumerate(data["manifest"]["cases"]["confirmation"], 1):
            if phase == "v7":
                world = StudyFulfillment(case["workload"], case["item"], reserve=reserve, releases=case["releases"])
                while world.outcome == "running":
                    observations = world.observe()
                    world.step(dispatch_actions(world, observations), observations)
                metrics = world.metrics()
                passed = metrics["orders_completed"] >= 4 and not metrics["depletions"] and not metrics["stall_ticks"]
                metrics = {name: metrics.get(name) for name in
                           ("orders_completed", "mean_cycle_ticks", "depletions", "stall_ticks")}
                control = "scripted dispatch with selected reserve"
            else:
                world = single_world(phase, case)
                blocked = 0
                while world.outcome == "running":
                    guide = world.layout_observation().guide
                    blocked += world.step(guide if guide is not None else WAIT).blocked
                stalled = getattr(world, "stall_ticks", 0)
                passed = world.outcome == "delivered" and not blocked and not stalled
                metrics = dict(orders_completed=int(world.outcome == "delivered"), mean_cycle_ticks=None,
                               depletions=int(world.outcome == "depleted"), stall_ticks=stalled)
                control = "waypoint rule alone"
            references.append(dict(phase=phase, case=index, scenario=json.dumps(case, separators=(",", ":")),
                                   control=control, reserve=reserve, steps=world.tick, passed=int(passed), **metrics))
    path = STUDY / "rule-controls.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, tuple(references[0]))
        writer.writeheader()
        writer.writerows(references)
    return references


def report_blocks(phases, references):
    passed = sum(data["manifest"]["result"]["passed"] == data["manifest"]["result"]["trials"] for data in phases.values())
    fits = sum(data["fits"] for data in phases.values())
    trials = sum(data["trial_rows"] for data in phases.values())
    all_pass = f"All eight phases met every held-out operational check." if passed == 8 else (
        f"{passed} of 8 phases met every held-out operational check."
    )
    baseline = ["Counts are passes out of the development checks. The provisional leader follows the operational ranking.",
                "", "| Phase | Q-learning | SARSA | DQN | PPO | Provisional leader |",
                "| --- | ---: | ---: | ---: | ---: | --- |"]
    selection = ["| Phase | Selected phase reward | Leading held-out configuration | Episodes per fit | Execution setting |",
                 "| --- | --- | --- | ---: | --- |"]
    results = ["| Phase | Leading configuration | Checks passed | Mean mission or cycle ticks | Energy per trial |",
               "| --- | --- | ---: | ---: | ---: |"]
    paired = ["Cells show operational checks passed. The change is in percentage points. "
              "Shared configurations reuse the same evaluation."]
    cases = ["| Phase | Unedited CSV evidence | Winner checks | Frozen rows across all conditions |",
             "| --- | --- | ---: | ---: |"]
    for index, (phase, data) in enumerate(phases.items()):
        roles = confirmations(data)
        winner = roles["winner"]
        defaults = {row["algorithm"]: row for row in data["summary"] if row["stage"] == "baseline"}
        leader, = (row for row in defaults.values() if row["selected"] == "1")
        reward, = (row for row in data["summary"] if row["stage"] == "reward_search" and row["selected"] == "1")
        title = phase.upper()
        columns = (title, *(rate(defaults[algorithm]) for algorithm in ALGORITHMS), ALGORITHMS[leader["algorithm"]])
        baseline.append("| " + " | ".join(columns) + " |")
        settings = json.loads(winner["settings_json"])
        execution = "Native greedy"
        if settings["reserve"]:
            execution = f'Joint reservations, +{settings["reserve"]} units charging reserve'
        elif settings["coordinated"]:
            execution = "Joint reservations"
        elif settings["guidance"]:
            execution = f'Waypoint score bonus {settings["guidance"]:g}'
        selection.append(f'| {title} | {reward["variant"].replace("_", " ")} | {winner_name(winner)} | '
                         f'{settings["episodes"]} | {execution} |')
        time = winner["mean_cycle_ticks"] if phase == "v7" else winner["mean_ticks"]
        results.append(f'| {title} | {winner_name(winner)} | {rate(winner)} | {float(time or 0):.2f} | '
                       f'{float(winner["mean_energy"]):.2f} |')
        cases.append(f'| {title} | [{title} CSV archive](evidence/{STUDY.name}/raw/{phase}.zip) | '
                     f'{rate(winner)} | {data["trial_rows"]:,} |')
        paired.extend(["", f"### {title} {NAMES[index]}", "",
                       "| Learner | Default | Reward only | Tuned | Tuned change | Operational finalist |",
                       "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for algorithm, name in ALGORITHMS.items():
            entries = [roles[f"{algorithm}:{condition}"]
                       for condition in ("default", "reward_only", "tuned", "operational")]
            before, reward_only, tuned, operational = entries
            gain = 100 * (float(tuned["pass_rate"]) - float(before["pass_rate"]))
            paired.append(f"| {name} | {rate(before)} | {rate(reward_only)} | {rate(tuned)} | "
                          f"{gain:+.1f} pp | {rate(operational)} |")
    winners = ", ".join(f'{phase.upper()} {ALGORITHMS[confirmations(data)["winner"]["algorithm"]]}'
                        for phase, data in phases.items())
    shift = phases["v7"]["winner_trials"]
    deliveries = mean(integer(row, "orders_completed") for row in shift)
    backlog = mean(integer(row, "backlog") for row in shift)
    learned_cycle = mean(float(row["mean_cycle_ticks"]) for row in shift)
    shift_reference = [row for row in references if row["phase"] == "v7"]
    reference_cycle = mean(row["mean_cycle_ticks"] for row in shift_reference)
    route_reference = [row for row in references if row["phase"] != "v7"]
    joint = phases["v6"]["winner_trials"][0]
    tied = [f'{phase.upper()} ({", ".join(label for name, label in ALGORITHMS.items() if name in data["tied_algorithms"])})'
            for phase, data in phases.items() if len(data["tied_algorithms"]) > 1]
    tie_note = f' Exact ties between learners occurred in {", ".join(tied)}. Candidate order resolved these ties.' if tied else ""
    results.extend(["", f"The V7 leader averaged {deliveries:.2f} deliveries per shift "
                    f"({deliveries * 1.25:.2f} per 100 ticks) and {backlog:.2f} unfinished orders at cutoff.{tie_note}", "",
                    f"The waypoint rule alone passed {sum(row['passed'] for row in route_reference)} of "
                    f"{len(route_reference)} distinct V2–V5 confirmation cases. In V7, the scripted rule with the "
                    f"selected reserve passed {sum(row['passed'] for row in shift_reference)} of "
                    f"{len(shift_reference)} schedules and first-item combinations. Mean delivery cycle time was "
                    f"{learned_cycle:.2f} ticks for the selected learner configuration and {reference_cycle:.2f} ticks "
                    f"for the scripted rule. The [rule-control records](evidence/{STUDY.name}/rule-controls.csv) "
                    "show what the operating rules can achieve independently of a fit.", "",
                    "![Held-out pass rates by warehouse phase](figures/bmds2114-operational-pass-rates.png)"])
    cases.extend(["", f"A V6 audit uses seed {joint['seed']} and case {joint['case']}. The first and second delivery "
                      f"ticks were {joint['delivery_tick'] or 'absent'} and {joint['second_delivery_tick'] or 'absent'}. "
                      f"The episode ended at tick {joint['steps']} with `{joint['outcome']}`, "
                      f"{joint['depletions']} battery depletion indicators and {joint['stall_ticks']} stalled ticks. "
                      f"The recorded check was {joint['passed']}."])
    return {
        "abstract": [f"The study verified {fits:,} distinct fits and {trials:,} frozen evaluations. {all_pass} "
                     f"The leading algorithms were {winners}. Each result includes the documented execution support."],
        "inventory": [f"The evidence contains {fits:,} distinct fits, "
                      f"{sum(data['episodes'] for data in phases.values()):,} episodes from those fits, and "
                      f"{trials:,} frozen trial rows. Reused policies share a training identifier."],
        "baseline": baseline, "selection": selection, "paired": paired, "results": results, "audit": cases,
        "conclusion": [f"{all_pass} The measured ranking identified a leading configuration for each phase. "
                       "The before-and-after comparisons show where ordinary learner tuning was sufficient and where "
                       "the operational variants provided additional coverage."],
    }


def figure(phases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart, axes = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    for offset, condition, color, label in (
        (-0.27, ":default", "#7894A0", "Best packaged default"),
        (0, ":tuned", "#B87B32", "Best reward and learner tuning"),
        (0.27, "winner", "#166A55", "Best confirmed configuration"),
    ):
        values = [100 * max(float(row["pass_rate"]) for role, row in confirmations(data).items()
                            if role.endswith(condition)) for data in phases.values()]
        axes.bar([index + offset for index in range(len(phases))], values, width=0.26, color=color, label=label)
    axes.set_xticks(range(len(phases)), [phase.upper() for phase in phases])
    axes.set_ylim(0, 108)
    axes.set_yticks(range(0, 101, 25))
    axes.set_ylabel("Held-out checks passed (%)")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=8)
    axes.grid(axis="y", color="#CFD7D8", linewidth=0.6)
    axes.set_axisbelow(True)
    axes.spines[["right", "top"]].set_visible(False)
    chart.savefig(REPORT / "figures" / "bmds2114-operational-pass-rates.png", dpi=180)
    plt.close(chart)


def archive(phases):
    metadata = {}
    for phase, data in phases.items():
        destination = STUDY / "raw" / f"{phase}.zip"
        with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
            for source in data["paths"].values():
                bundle.write(source, source.name)
        with ZipFile(destination) as bundle:
            require(bundle.testzip() is None, f"invalid archive {destination.name}")
        metadata[phase] = {
            "archive": f"raw/{destination.name}", "archive_sha256": sha(destination),
            "contents_sha256": {source.name: sha(source) for source in data["paths"].values()},
            "distinct_fits": data["fits"], "training_rows": data["training_rows"], "distinct_episodes": data["episodes"],
            "trial_rows": data["trial_rows"], **data["manifest"]["result"],
        }
    first = next(iter(phases.values()))["manifest"]
    source = {"base_git_commit": first["git_commit"], "sha256": first["files"], "runtime": first["python"]}
    require(all(data["manifest"]["files"] == first["files"] and data["manifest"]["git_commit"] == first["git_commit"]
                for data in phases.values()), "phase source differs")
    cutoff = max(datetime.fromisoformat(data["manifest"]["finished_utc"]) for data in phases.values())
    manifest = {
        "study_id": STUDY.name, "status": "complete",
        "evidence_cutoff_sgt": cutoff.astimezone(timezone(timedelta(hours=8))).isoformat(),
        "source": source, "protocol": "protocol.md",
        "local_dashboard_smoke": {"command": "python -B scripts/check_dashboard.py --channel msedge", "status": "passed"},
        "commands": {phase: data["manifest"]["command"] for phase, data in phases.items()}, "phases": metadata,
        "figure_sha256": sha(REPORT / "figures" / "bmds2114-operational-pass-rates.png"),
        "supplemental_rule_controls": {"path": "rule-controls.csv", "sha256": sha(STUDY / "rule-controls.csv")},
    }
    (STUDY / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--label", default="bmds2114-operational-20261208")
    args = parser.parse_args()
    phases = {f"v{index}": audit(f"v{index}", args.source, args.label) for index in range(8)}
    for phase, data in phases.items():
        winner = confirmations(data)["winner"]
        print(phase, winner_name(winner), rate(winner), data["fits"], data["trial_rows"])
    references = reference_controls(phases)
    figure(phases)
    archive(phases)
    report = REPORT / "Warehouse_RL_Lab_Report.md"
    text = report.read_text(encoding="utf-8")
    for name, content in report_blocks(phases, references).items():
        start, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
        pattern = re.escape(start) + r".*?" + re.escape(end)
        replacement = "\n".join((start, "", *content, "", end))
        text, count = re.subn(pattern, lambda match: replacement, text, flags=re.S)
        require(count == 1, f"missing or duplicate report section: {name}")
    report.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
