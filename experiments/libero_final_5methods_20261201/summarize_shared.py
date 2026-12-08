"""Report the matched shared-checkpoint or LIBERO-Long evaluation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from run_partition import LONG_CKPT, LONG_REVISION, REVISIONS, SHARED_CKPT, SHARED_REVISION


METHODS = (
    ("adp_capped", "VLA-ADP", "Capped at 3"),
    ("dual30_fixed_hybrid_capped", "Ours hybrid", "Capped at 3"),
    ("adp_uncapped", "VLA-ADP", "Uncapped"),
    ("dual30_fixed_hybrid_uncapped", "Ours hybrid", "Uncapped"),
)


def read_counts(folder, method, suites, revision):
    totals = {suite: Counter() for suite in suites}
    seen = set()
    for line in (folder / "partitions.tsv").read_text().splitlines():
        partition, gpu, suite, tasks = line.split("\t")
        for task in map(int, tasks.split(",")):
            if (suite, task) in seen or int(gpu) not in (2, 3, 4, 5):
                raise ValueError(f"Invalid assignment in {line}")
            seen.add((suite, task))
            path = folder / "raw" / method / partition / f"task_{task}.json"
            if not path.is_file():
                continue
            record = json.loads(path.read_text())
            expected = (method, suite, task, int(gpu), revision)
            actual = tuple(record[key] for key in ("method", "suite", "task_id", "gpu", "checkpoint_revision"))
            episodes = record["episodes"]
            if actual != expected or [e["init_id"] for e in episodes] != list(range(50)):
                raise ValueError(f"Invalid checkpoint, assignment or initialization list in {path}")
            totals[suite].update({
                "episodes": len(episodes),
                "successes": sum(e["success"] for e in episodes),
                "chunks": sum(e["chunks"] for e in episodes),
                "removed": sum(e["tokens_removed"] for e in episodes),
            })
    if seen != {(suite, task) for suite in suites for task in range(10)}:
        raise ValueError("The partition list must cover exactly tasks 0–9 of each selected suite")
    return totals


def success(counts):
    n = counts["episodes"]
    s = counts["successes"]
    return f"{s:,}/{n:,} ({s/n:.1%})" if n else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--include-dual40-capped", action="store_true")
    parser.add_argument("--include-unpruned", action="store_true")
    args = parser.parse_args()
    if args.include_dual40_capped and not args.long:
        parser.error("--include-dual40-capped requires --long")
    suites = ("long",) if args.long else tuple(REVISIONS)
    methods = (("unpruned", "OpenVLA-OFT", "Unpruned"), *METHODS) if args.long or args.include_unpruned else METHODS
    if args.include_dual40_capped:
        methods += (("dual40_fixed_capped", "Ours Dual-40 fixed", "Capped at 3"),)
    checkpoint = LONG_CKPT if args.long else SHARED_CKPT
    revision = LONG_REVISION if args.long else SHARED_REVISION
    expected = 500 * len(suites)
    lines = [
        "# LIBERO-Long Table 1 comparison" if args.long else "# Shared-checkpoint Dual-30 comparison",
        "",
        f"OpenVLA-OFT checkpoint `{checkpoint}` at revision `{revision}`.",
        ("Dual-30 uses 62 agent / 92 wrist. Dual-40 uses 82 agent / 123 wrist when pruning." if args.include_dual40_capped else
         "Pruned calls use a fixed 62 agent / 92 wrist split."),
        ("Ours uses the original agent and wrist scorers on Long. All methods use the same "
         "Long task assignment on GPUs 2–5, 50 inits per task and a 520-action limit.") if args.long else
        ("Ours uses the original agent scorer for Spatial and Object, the part-aware v2 agent scorer for Goal, "
         "and the original wrist scorer throughout. GPUs 2–5 use the fixed Table 1 task assignment."),
        "Partial rows show the outcomes saved to date.",
        "",
        ("| Method | Gate | Success on Long | Tokens removed | Saved |" if args.long else
         "| Method | Gate | Spatial | Object | Goal | Overall | Tokens removed | Saved |"),
        "| --- | --- |" + " ---: |" * (3 if args.long else 6),
    ]
    saved = 0
    for method, label, gate in methods:
        partitions = read_counts(args.folder, method, suites, revision)
        total = sum(partitions.values(), Counter())
        saved += total["episodes"]
        if args.require_complete and any(row["episodes"] != 500 for row in partitions.values()):
            raise ValueError(f"{method} has only {total['episodes']:,}/{expected:,} saved episodes")
        reduction = f"{total['removed']/(512*total['chunks']):.2%}" if total["chunks"] else "—"
        scores = [success(total)] if args.long else [success(row) for row in (*partitions.values(), total)]
        lines.append(f"| {label} | {gate} | " + " | ".join(scores) +
                     f" | {reduction} | {total['episodes']:,}/{expected:,} |")
    lines += ["", f"**{saved:,}/{expected*len(methods):,} episodes saved.**", "",
              "[Task-to-GPU map](partitions.tsv) · [Run log](launcher.log) · [Raw episode records](raw/)"]
    if args.include_unpruned and not args.long:
        lines[-1] += " · [Unpruned run log](launcher_unpruned.log)"
    lines.append("")
    tmp = args.folder / "RESULTS.next"
    tmp.write_text("\n".join(lines))
    tmp.replace(args.folder / "RESULTS.md")


if __name__ == "__main__":
    main()
