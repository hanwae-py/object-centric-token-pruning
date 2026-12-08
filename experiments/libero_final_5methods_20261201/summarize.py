#!/usr/bin/env python3
"""Update the results table from completed NAS task records."""

from collections import defaultdict
import json
from pathlib import Path
import sys

from run_partition import DYNAMIC_BUDGETS, METHODS, NO_GATE_LABELS, REVISIONS


ROOT = Path(__file__).resolve().parent
NEW_AGENT = "dual30_fixed_new_agent_capped"
AGENT_V3 = "dual30_fixed_agent_v3_capped"
HYBRID_AGENT = "dual30_fixed_hybrid_capped"
UNCAPPED_HYBRID = "dual30_fixed_hybrid_uncapped"
REFERENCE_70_106 = "dual_fixed_70_106_reference"


def add_70_106_reference(records, expected):
    folder = ROOT.parent / "mlp_fixed_70_106_20261130" / "raw"
    for path in folder.glob("*/task_*.json"):
        record = json.loads(path.read_text())
        key = record["suite"], record["task_id"]
        episodes = record["episodes"]
        if (path.parent.name, record["gpu"]) != expected[key] or key in records[REFERENCE_70_106]:
            raise RuntimeError(f"Unexpected or duplicate reference assignment in {path}")
        if (record["agent"], record["wrist"]) != (70, 106) or [e["init_id"] for e in episodes] != list(range(50)):
            raise RuntimeError(f"Unexpected 70/106 configuration or incomplete reference in {path}")
        records[REFERENCE_70_106][key] = [
            {**episode, "tokens_removed": 336 * episode["pruned_chunks"]} for episode in episodes
        ]


def main():
    records = defaultdict(dict)
    expected = {}
    for line in (ROOT / "partitions.tsv").read_text().splitlines():
        label, gpu, suite, task_ids = line.split("\t")
        for task_id in map(int, task_ids.split(",")):
            expected[suite, task_id] = (label, int(gpu))
    if set(expected) != {(suite, task) for suite in REVISIONS for task in range(10)}:
        raise RuntimeError("The partition file must cover all three suites.")
    for path in (ROOT / "raw").glob("*/*/task_*.json"):
        record = json.loads(path.read_text())
        method, suite, task = record["method"], record["suite"], record["task_id"]
        key = suite, task
        if (path.parent.name, record["gpu"]) != expected[key] or key in records[method]:
            raise RuntimeError(f"Unexpected or duplicate assignment in {path}")
        episodes = record["episodes"]
        if [row["init_id"] for row in episodes] != list(range(50)):
            raise RuntimeError(f"Incomplete episode record in {path}")
        if method in NO_GATE_LABELS.values() and (
            record["checkpoint_revision"] != REVISIONS[suite]
            or any(row["tokens_removed"] != 358 * row["chunks"] for row in episodes)
        ):
            raise RuntimeError(f"Unexpected checkpoint or no-gate token count in {path}")
        records[method][key] = episodes

    total = sum(map(len, records.values())) * 50
    if sys.argv[1:2] == ["--require-complete"]:
        for method in sys.argv[2:]:
            if set(records[method]) != set(expected):
                raise RuntimeError(f"Found {len(records[method]) * 50}/1500 expected episodes for {method}")
    table_methods = {}
    no_gate_run = (ROOT / "status_no_gate_dual30.txt").is_file()
    dynamic_run = (ROOT / "status_dynamic_splits.txt").is_file()
    for method, config in METHODS.items():
        table_methods[method] = config
        if method == "dual30_fixed_capped":
            table_methods[NEW_AGENT] = ("Ours Dual-30 fixed (new agent)", "Capped at 3", 62, 92)
            table_methods[AGENT_V3] = ("Ours Dual-30 fixed (3rd agent MLP)", "Capped at 3", 62, 92)
            table_methods[HYBRID_AGENT] = ("Ours Dual-30 fixed (original agent + Goal v2)", "Capped at 3", 62, 92)
        if method == "dual30_fixed":
            table_methods[UNCAPPED_HYBRID] = ("Ours Dual-30 fixed (original agent + Goal v2)", "Uncapped", 62, 92)
            if no_gate_run:
                table_methods[NO_GATE_LABELS["adp_uncapped"]] = ("ADP Dual-30", "No gate", 62, 92)
                table_methods[NO_GATE_LABELS["dual30_fixed"]] = (
                    "Ours Dual-30 fixed (original agent + Goal v2)", "No gate", 62, 92
                )
            table_methods[REFERENCE_70_106] = ("Ours fixed 70/106", "Uncapped", 70, 106)
    if dynamic_run:
        table_methods["dual30_dynamic"] = ("Ours Dual-30 dynamic", "Uncapped", None, 77)
        table_methods["dual40_dynamic"] = ("Ours Dual-40 dynamic", "Uncapped", None, 102)
    total_expected = 1500 * (len(table_methods) - 1)
    add_70_106_reference(records, expected)
    lines = [
        "# LIBERO matched evaluations on GPUs 2–5", "",
        f"**{total:,}/{total_expected:,} episodes saved** across the matched runs and gate follow-ups.",
        "Each complete method covers",
        "Spatial, Object, and Goal with suite-specific checkpoints and init IDs 0–49.", "",
        "All methods use the task-to-GPU mapping from the 70/106 sweep.",
        "ADP uses the preserved ADP evaluator. Ours and unpruned use their",
        "preserved paper evaluators. The raw timings follow each evaluator’s timer scope.", "",
    ]
    if no_gate_run:
        lines += ["No-gate Dual-30 prunes every policy call from the first chunk, retaining 62 agent and 92 wrist patches. "
                  "Ours uses the original agent scorer for Spatial and Object, Goal v2 for Goal, and the original wrist scorer throughout.", ""]
    if dynamic_run:
        lines += ["The dynamic runs reproduce the original variants with the original agent and wrist MLPs in all three suites. "
                  "An empty wrist mask retains the full wrist view and 77 or 102 agent patches. "
                  "Overall token reduction includes those fallback calls.", ""]
    lines += [
        "| Method | Gate | GPU IDs | Agent/wrist on pruned calls | Tokens removed per chunk | Overall token reduction | Spatial | Object | Goal | Overall success | Saved |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, (name, gate, agent, wrist) in table_methods.items():
        tasks = records[method]
        episodes = [row for task in tasks.values() for row in task]
        chunks = sum(row["chunks"] for row in episodes)
        removed = sum(row["tokens_removed"] for row in episodes)
        completed = len(episodes) == 1500
        mean = f"{removed / chunks:.1f}" if completed else "—"
        reduction = f"{removed / (512 * chunks):.2%}" if completed else "—"
        suite_results = []
        for suite in REVISIONS:
            rows = [row for (s, _), task in tasks.items() if s == suite for row in task]
            suite_results.append(f"{sum(row['success'] for row in rows) / 500:.1%}" if len(rows) == 500 else "—")
        success = sum(row["success"] for row in episodes)
        overall = f"{success / 1500:.1%} ({success:,}/1,500)" if completed else "—"
        split = f"{agent}/{wrist}" if method != "unpruned" else "—"
        if method in DYNAMIC_BUDGETS:
            total_budget, wrist_cap = DYNAMIC_BUDGETS[method]
            split = f"Variable, wrist ≤ {wrist_cap} of {total_budget}"
        lines.append(f"| {name} | {gate} | 2, 3, 4, 5 | {split} | {mean} | {reduction} | "
                     f"{' | '.join(suite_results)} | {overall} | {len(episodes):,}/1,500 |")
    lines += ["", "[GPU assignments](partitions.tsv) · [Overnight run log](launcher.log) · "
              "[Capped Ours run log](launcher_capped_ours.log) · "
              "[Capped new-agent run log](launcher_capped_new_agent.log) · "
              "[Capped agent v3 run log](launcher_capped_agent_v3.log) · "
              "[Capped hybrid run log](launcher_capped_hybrid.log) · "
              "[Uncapped hybrid run log](launcher_uncapped_hybrid.log) · [Raw episode records](raw/)"]
    if no_gate_run:
        lines[-1] += " · [No-gate run log](launcher_no_gate_dual30.log)"
    if dynamic_run:
        lines[-1] += " · [Dynamic-split run log](launcher_dynamic_splits.log)"
    temporary = ROOT / "RESULTS.next"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(ROOT / "RESULTS.md")


if __name__ == "__main__":
    main()
