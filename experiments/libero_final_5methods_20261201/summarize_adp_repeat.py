#!/usr/bin/env python3
"""Compare the capped ADP repeat with the matched four-GPU reference."""

import argparse
from collections import Counter
import json
from pathlib import Path

from run_partition import REVISIONS


ROOT = Path(__file__).resolve().parent


def task_record(path, gpu, suite, task):
    row = json.loads(path.read_text())
    identity = row["method"], row["gpu"], row["suite"], row["task_id"], row["checkpoint_revision"]
    expected = "adp_capped", gpu, suite, task, REVISIONS[suite]
    if identity != expected:
        raise ValueError(f"{path}: unexpected identity {identity}")
    episodes = row["episodes"]
    if [episode["init_id"] for episode in episodes] != list(range(50)):
        raise ValueError(f"{path}: expected all 50 initializations in order")
    return episodes


def score(successes, episodes):
    return f"{successes:,}/{episodes:,} ({successes/episodes:.1%})" if episodes else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    totals = {suite: Counter() for suite in REVISIONS}
    differences = []
    for line in (folder / "partitions.tsv").read_text().splitlines():
        part, gpu, suite, tasks = line.split("\t")
        counts = totals[suite]
        for task in map(int, tasks.split(",")):
            record = Path("raw/adp_capped") / part / f"task_{task}.json"
            reference = task_record(ROOT / record, int(gpu), suite, task)
            counts["reference"] += sum(ep["success"] for ep in reference)
            counts["expected"] += len(reference)
            if not (folder / record).is_file():
                continue
            repeat = task_record(folder / record, int(gpu), suite, task)
            for original, rerun in zip(reference, repeat):
                counts["saved"] += 1
                counts["matched_ref"] += original["success"]
                counts["repeat"] += rerun["success"]
                counts["different_budget_totals"] += any(original[key] != rerun[key] for key in ("chunks", "tokens_removed"))
                if original["success"] != rerun["success"]:
                    counts["flips"] += 1
                    differences.append((suite, task, rerun["init_id"], original["success"], rerun["success"]))

    total = sum(totals.values(), Counter())
    if total["expected"] != 1500 or total["reference"] != 1452:
        raise ValueError("The four-GPU resubmission reference must be 1,452/1,500")
    if args.require_complete and total["saved"] != total["expected"]:
        raise ValueError(f"Only {total['saved']:,}/{total['expected']:,} episodes were saved")
    md = [
        "# Capped VLA-ADP Dual-30 repeat", "",
        "Both runs use the fixed 62/92 split, the cap of three consecutive pruned chunks, "
        "the same suite-specialist checkpoints, physical GPU UUIDs, task assignment, and canonical init IDs. "
        "The repeat takes the exact evaluator wrapper from the original four-GPU launch.",
        "", f"**Progress: {total['saved']:,}/{total['expected']:,} episodes saved.**", "",
        "| Suite | Full reference | Reference on saved pairs | Repeat on saved pairs | Outcome flips |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for suite, row in (*totals.items(), ("overall", total)):
        md.append(f"| {suite.title()} | {score(row['reference'], row['expected'])} | "
                  f"{score(row['matched_ref'], row['saved'])} | {score(row['repeat'], row['saved'])} | "
                  f"{row['flips']} |")
    md.extend(["", f"Among completed pairs, {total['different_budget_totals']:,} episodes differ in "
                "total calls or tokens removed.", ""])
    if differences:
        md += ["| Suite | Task | Init | Reference | Repeat |", "| --- | ---: | ---: | --- | --- |"]
        for suite, task, init, original, rerun in differences:
            md.append(f"| {suite.title()} | {task} | {init} | {'Success' if original else 'Failure'} | "
                      f"{'Success' if rerun else 'Failure'} |")
        md.append("")
    temp = folder / "RESULTS.next"
    temp.write_text("\n".join(md) + "\n")
    temp.replace(folder / "RESULTS.md")


if __name__ == "__main__":
    main()
