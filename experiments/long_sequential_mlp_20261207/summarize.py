#!/usr/bin/env python3
"""Compare the sequential scorer and capped ADP on identical task and init IDs."""

import argparse
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
REFERENCE = BASE.parent / "libero_final_5methods_20261201/long_table1_20261203/raw"
DEVICE_BY_TASK = (2, 2, 2, 3, 3, 3, 4, 4, 5, 5)
REVISION = "95220f9a3421a7ff12d4218e73d09ade830fa9a3"


def read_runs(directory, method):
    runs = {}
    for path in sorted(directory.glob("*/task_*.json")):
        task_record = json.loads(path.read_text())
        task = task_record["task_id"]
        if (task_record["suite"] != "long" or task_record["method"] != method
                or task_record["checkpoint_revision"] != REVISION or not 0 <= task < 10
                or task_record["gpu"] != DEVICE_BY_TASK[task] or task in runs):
            raise ValueError(f"Incompatible Long record {path}")
        episodes = task_record["episodes"]
        if [row["init_id"] for row in episodes] != list(range(50)):
            raise ValueError(f"Expected all 50 canonical initial states in {path}")
        runs[task] = episodes
    return runs


def summarize(ours, adp):
    if set(adp) != set(range(10)):
        raise ValueError("Missing matched capped ADP baseline tasks")
    lines = ["| Task | Episodes | Sequential MLP | ADP | MLP-only wins | ADP-only wins |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    total = [0] * 5
    chunks = removed = adp_chunks = adp_removed = 0
    for task, ours_episodes in sorted(ours.items()):
        pairs = [(one["success"], two["success"]) for one, two in zip(ours_episodes, adp[task])]
        results = [len(pairs), sum(a for a, _ in pairs), sum(b for _, b in pairs),
                   sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)]
        lines.append("| " + " | ".join(str(value) for value in [task, *results]) + " |")
        total = [count + value for count, value in zip(total, results)]
        chunks += sum(row["chunks"] for row in ours_episodes)
        removed += sum(row["tokens_removed"] for row in ours_episodes)
        adp_chunks += sum(row["chunks"] for row in adp[task])
        adp_removed += sum(row["tokens_removed"] for row in adp[task])
    lines.append("| Total | " + " | ".join(map(str, total)) + " |")
    n, ours_wins, adp_wins, _, _ = total
    if n:
        lines += ["", f"Sequential MLP {100 * ours_wins / n:.1f}%, matched ADP {100 * adp_wins / n:.1f}%.",
                  f"Overall token reduction: sequential MLP {100 * removed / (512 * chunks):.2f}%, "
                  f"ADP {100 * adp_removed / (512 * adp_chunks):.2f}%."]
    return f"Complete canonical episodes: {n}/500\n\n" + "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=BASE / "raw")
    parser.add_argument("--uncapped", action="store_true")
    args = parser.parse_args()
    suffix = "_uncapped" if args.uncapped else ""
    adp = "adp_uncapped" if args.uncapped else "adp_capped"
    print(summarize(read_runs(args.raw, "learned" + suffix), read_runs(REFERENCE / adp, adp)))
