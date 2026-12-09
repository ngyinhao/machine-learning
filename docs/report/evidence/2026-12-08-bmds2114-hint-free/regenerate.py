import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
PREFIX = "bmds2114-"
SCREEN = tuple(f"scratch-screen-20261208-{phase}" for phase in (
    "v0-v1", "v2-v3", "v4", "v5", "v6", "v7",
))
EXTENSION = "saved-runs-course-extension-20261208"
FOLLOW_UP = (
    "scratch-retry-20261208-v1", "varied-charge-20261208-v2",
    "v3-locked-operations-20261208",
    *(f"v3-dqn-{stage}-matched-operations-20261208"
      for stage in ("default", "reward-only", "tuned")),
    "v4-ppo-offset-transfer-charging-20261208",
    *(f"v5-{learner}-traffic-validation-20261208"
      for learner in ("q_learning", "sarsa", "ppo")),
    *(f"v6-{learner}-operations-replication-20261208"
      for learner in ("q_learning", "sarsa")),
)
STAGES = ("default", "reward_only", "tuned")
LEARNERS = {
    "Q-learning": "q_learning", "SARSA": "sarsa", "DQN": "dqn",
    "REINFORCE": "reinforce", "A2C-related Actor–Critic": "actor_critic", "PPO": "ppo",
}
METRICS = ("orders_completed", "depletions", "blocked", "stalls", "denials", "cost_ticks", "energy")


def stream_sha256(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def load_exports(verify):
    with (ROOT / "file-inventory.csv").open(newline="", encoding="utf-8") as stream:
        members = list(csv.DictReader(stream))
    wanted = {
        f"{PREFIX}{stem}-trials.csv" for stem in (*SCREEN, EXTENSION, *FOLLOW_UP)
    } | {
        f"{PREFIX}varied-charge-20261208-v2-verified-f2cd8acf8c78-reproduce-replication-seed-{seed}.json"
        for seed in (7901, 7907)
    } | {
        f"{PREFIX}v7-checkpoints-20261208-confirmation-{stage}-seed-{seed}-{panel}-trials.csv"
        for stage, panel in (
            ("default", "replication"), ("reward_only", "replication"),
            ("matched_single_table", "replication"), ("factored", "replication"),
            ("selected_checkpoint", "replication"), ("selected_checkpoint", "initial"),
        )
        for seed in (8423, 8443)
    }
    archives = defaultdict(dict)
    for row in members:
        archives[row["archive"]][row["member"]] = row
    exports = {}
    for archive, inventory in sorted(archives.items()):
        if not verify and not any(Path(name).name in wanted for name in inventory):
            continue
        seen = set()
        with tarfile.open(ROOT / "raw" / archive, "r|xz") as handle:
            for item in handle:
                if item.name in seen or not item.isfile() or item.name not in inventory:
                    raise ValueError(f"Unexpected archive member {archive}/{item.name}")
                seen.add(item.name)
                expected = inventory[item.name]
                name = Path(item.name).name
                if name in wanted:
                    with handle.extractfile(item) as stream:
                        data = stream.read()
                    if verify and hashlib.sha256(data).hexdigest() != expected["sha256"]:
                        raise ValueError(f"SHA-256 mismatch for {name}")
                    text = data.decode("utf-8-sig")
                    exports[name] = (json.loads(text) if name.endswith(".json")
                                     else list(csv.DictReader(io.StringIO(text, newline=""))))
                elif verify:
                    with handle.extractfile(item) as stream:
                        if stream_sha256(stream) != expected["sha256"]:
                            raise ValueError(f"SHA-256 mismatch for {item.name}")
                if item.size != int(expected["bytes"]):
                    raise ValueError(f"Size mismatch for {item.name}")
        if seen != inventory.keys():
            raise ValueError(f"Missing members in {archive}")
    if exports.keys() != wanted:
        raise ValueError(f"Missing result sources: {wanted - exports.keys()}")
    if verify:
        print(f"Verified SHA-256 and size for {len(members)} originals in {len(archives)} archives.")
    return exports


def aggregate(rows):
    cases = {(str(row["seed"]), str(row["case"]), str(row["evaluation_seed"])) for row in rows}
    if len(cases) != len(rows):
        raise ValueError("Repeated frozen case within a configuration and panel")
    return {
        "passes": sum(int(row["passed"]) for row in rows),
        "trials": len(rows),
        "fits": len({str(row["seed"]) for row in rows}),
        **{f"mean_{metric}": mean(float(row[metric]) for row in rows) for metric in METRICS},
    }


def confirmed_rows(exports, stem):
    return [row for row in exports[f"{PREFIX}{stem}-trials.csv"]
            if row["split"] == "confirmation"]


def common_screen(exports):
    groups = defaultdict(list)
    match = defaultdict(set)
    for stem in (*SCREEN, EXTENSION):
        for row in confirmed_rows(exports, stem):
            stage = "tuned" if row["stage"] == "tuned_budget" else row["stage"]
            key = row["phase"], row["algorithm"], stage
            groups[key].append(row)
            match[key].add((row["seed"], row["case"], row["evaluation_seed"], row["scenario_json"]))
    if len(groups) != 144:
        raise ValueError("Expected 144 phase, learner, and stage groups")
    for (phase, _, _), cases in match.items():
        if cases != match[(phase, "q_learning", "default")]:
            raise ValueError(f"Confirmation case mismatch in {phase}")
    return [dict(phase=phase, algorithm=algorithm, stage=stage, **aggregate(rows))
            for (phase, algorithm, stage), rows in sorted(groups.items())]


def follow_up(exports):
    groups = defaultdict(list)
    for stem in FOLLOW_UP:
        for row in confirmed_rows(exports, stem):
            key = row["phase"], row["algorithm"], row["stage"], stem
            groups[key].append(row)
    for name, records in exports.items():
        if "checkpoints" in name:
            for row in records:
                key = "v7", row["algorithm"], row["stage"], f"v7-checkpoints-{row['panel']}"
                groups[key].append(row)
        if "replication" in name and name.endswith(".json"):
            evaluation = records["evaluation"]
            key = "v2", "sarsa", "selected", "varied-charge-replication"
            groups[key].extend(dict(row, seed=evaluation["training_seed"]) for row in evaluation["trials"])
    return [dict(phase=phase, algorithm=algorithm, stage=stage, source=source, **aggregate(rows))
            for (phase, algorithm, stage, source), rows in sorted(groups.items())]


def check_report(report, records):
    expected = {(row["phase"], row["algorithm"], row["stage"]):
                f"{row['passes']}/{row['trials']}" for row in records}
    text = report.read_text(encoding="utf-8")
    heading = re.search(
        r"^## 6\.\d+ (?:Initial screening results|Before-and-after comparison across all phases)$",
        text,
        flags=re.MULTILINE,
    )
    if heading is None:
        raise ValueError("Report is missing the initial screening results section")
    section = re.split(r"^#{1,2} ", text[heading.end():], maxsplit=1, flags=re.MULTILINE)[0]
    seen = set()
    phase = None
    for line in section.splitlines():
        if re.fullmatch(r"### V[0-7]", line):
            phase = line[-2:].lower()
        if line.startswith("|"):
            cells = [cell.strip().strip("*") for cell in line.strip("|").split("|")]
            if cells[0] in LEARNERS:
                for stage, value in zip(STAGES, cells[1:4], strict=True):
                    key = phase, LEARNERS[cells[0]], stage
                    if value != expected[key]:
                        raise ValueError(f"Report mismatch for {key}: {value} != {expected[key]}")
                    seen.add(key)
    if seen != expected.keys():
        raise ValueError("Report is missing common-screen comparison cells")
    print(f"Matched all {len(seen)} initial-screen pass counts and denominators.")


def write_table(name, records):
    path = ROOT / "derived" / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description="Rebuild the report's trial aggregates from archived originals.")
    parser.add_argument("--verify", action="store_true", help="Verify every archived member with SHA-256.")
    parser.add_argument("--report", type=Path, help="Cross-check the report's initial-screen comparison cells.")
    args = parser.parse_args()
    exports = load_exports(args.verify)
    common = common_screen(exports)
    if args.report:
        check_report(args.report, common)
    write_table("common-screen.csv", common)
    write_table("follow-up.csv", follow_up(exports))


if __name__ == "__main__":
    main()
