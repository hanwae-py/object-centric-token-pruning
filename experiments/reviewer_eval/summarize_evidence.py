#!/usr/bin/env python3
"""Validate the matched episode files and publish the resubmission evidence."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import comb
from pathlib import Path
from statistics import mean, stdev

from typing import NamedTuple


ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parent / "libero_final_5methods_20261201"
SUITES = ("spatial", "object", "goal")


class Method(NamedTuple):
    label: str
    directory: str


MAIN_METHODS = (
    Method("OpenVLA-OFT", "unpruned"),
    Method("VLA-ADP Dual-30, capped", "adp_capped"),
    Method("Ours Dual-30, original agent, capped", "dual30_fixed_capped"),
    Method("Ours Dual-30, hybrid agent, capped", "dual30_fixed_hybrid_capped"),
)
GATE_FOLLOWUP = (
    Method("VLA-ADP Dual-30, uncapped", "adp_uncapped"),
    Method("Ours Dual-30, hybrid agent, uncapped", "dual30_fixed_hybrid_uncapped"),
)
MOTION_GATE_SWEEP = (
    ("Capped at 3", MAIN_METHODS[1], MAIN_METHODS[3]),
    ("Uncapped", GATE_FOLLOWUP[0], GATE_FOLLOWUP[1]),
    ("No gate", Method("ADP Dual-30", "adp_no_gate"), Method("Ours Dual-30", "dual30_fixed_hybrid_no_gate")),
)
SHARED_SWEEP = (
    (Method("OpenVLA-OFT", "unpruned"), "Off"),
    (MAIN_METHODS[1], "Capped at 3"),
    (MAIN_METHODS[3], "Capped at 3"),
    (GATE_FOLLOWUP[0], "Uncapped"),
    (GATE_FOLLOWUP[1], "Uncapped"),
)
LONG_SWEEP = SHARED_SWEEP + ((Method("Ours Dual-40", "dual40_fixed_capped"), "Capped at 3"),)
DYNAMIC_FOLLOWUP = (
    (Method("Dual-30 dynamic", "dual30_dynamic"), 154, 333),
    (Method("Dual-40 dynamic", "dual40_dynamic"), 205, 358),
)
GOAL_ABLATIONS = tuple(Method(label, f"hybrid_without_{role}") for role, label in (
    ("target", "Without target"),
    ("goal", "Without destination"),
    ("hand", "Without compact gripper"),
    ("route", "Without route"),
    ("closed_drawer_border", "Without closed-drawer border"),
))
CONTROLS = (
    Method("Specialist ADP agent-only", "agent_only_adp"),
    Method("Specialist Ours agent-only", "agent_only_ours"),
    Method("Shared ADP agent-only", "shared_agent_adp"),
    Method("Shared Ours agent-only", "shared_agent_ours"),
    Method("Random patches", "random"),
    Method("Image center", "center"),
    Method("Projected objects", "objects"),
    Method("Hand only", "hand"),
    Method("Target only", "target"),
    Method("Destination only", "goal"),
    Method("Hand, target, goal and drawer border", "without_route"),
    Method("All regions including route", "full"),
    Method("Hybrid scorer audit", "scorer_audit"),
)


def checked_task(path, task, gpu, suite):
    result = json.loads(path.read_text())
    assert (result["gpu"], result["suite"], result["task_id"]) == (gpu, suite, task)
    episodes = result["episodes"]
    assert {e["init_id"] for e in episodes} == set(range(50)) and len(episodes) == 50
    assert all(isinstance(e["success"], bool) for e in episodes)
    return episodes


def load(root, name, partition_file=MAIN / "partitions.tsv"):
    rows = {}
    for line in partition_file.read_text().splitlines():
        folder, gpu, suite, tasks = line.split("\t")
        for task in map(int, tasks.split(",")):
            path = root / name / folder / f"task_{task}.json"
            if path.is_file():
                rows.update({(suite, task, e["init_id"]): e for e in checked_task(path, task, int(gpu), suite)})
    return rows


def atomic(path, text):
    temp = path.with_suffix(path.suffix + ".new")
    temp.write_text(text)
    temp.replace(path)


def stats(rows, init_min=0):
    out = {}
    for group in (*SUITES, "total"):
        episodes = [e for (suite, _, init), e in rows.items() if init >= init_min and (group == "total" or suite == group)]
        counts = Counter(n for e in episodes for n in e.get("tokens", []))
        chunks = sum(e.get("chunks", len(e.get("tokens", []))) for e in episodes)
        if chunks:
            kept = sum(512 * e.get("chunks", 0) - e["tokens_removed"] if "tokens_removed" in e
                       else sum(e["tokens"]) for e in episodes)
            pruned = sum(e.get("pruned_chunks", sum(n < 512 for n in e.get("tokens", []))) for e in episodes)
            if not counts and not pruned and kept < 512 * chunks:
                removed = 512 * chunks - kept
                n, remainder = divmod(removed, 358)
                pruned = n if not remainder else None
        else:
            kept, pruned = 0, None
        out[group] = dict(n=len(episodes), successes=sum(e["success"] for e in episodes), chunks=chunks,
                          kept=kept, pruned=pruned, mask_counts=counts)
    return out


def dynamic_split_results():
    status = MAIN / "status_dynamic_splits.txt"
    if not status.is_file() or status.read_text().strip() != "complete":
        return None
    results = {}
    for method, nominal, fallback in DYNAMIC_FOLLOWUP:
        rows = load(MAIN / "raw", method.directory)
        expected = {(suite, task, init) for suite in SUITES for task in range(10) for init in range(50)}
        if rows.keys() != expected:
            raise ValueError(f"{method.label} must have all 1,500 episodes before publication")
        for episode in rows.values():
            active = episode["pruned_chunks"]
            fallback_calls = episode["fallback_chunks"]
            removed = (active - fallback_calls) * (512 - nominal) + fallback_calls * (512 - fallback)
            if not 0 <= fallback_calls <= active <= episode["chunks"] or episode["tokens_removed"] != removed:
                raise ValueError(f"Inconsistent dynamic token accounting in {method.label}")
        results[method.directory] = stats(rows)
    return results


def complete_sweep_stats(folder, method, suites=SUITES):
    rows = load(folder / "raw", method.directory, folder / "partitions.tsv")
    expected = {(suite, task, init) for suite in suites for task in range(10) for init in range(50)}
    if rows.keys() != expected:
        raise ValueError(f"Incomplete {method.label} result in {folder}")
    return stats(rows)


def paireffects(a, b):
    assert a.keys() == b.keys()
    wins = sum(e["success"] and not b[k]["success"] for k, e in a.items())
    losses = sum(not e["success"] and b[k]["success"] for k, e in a.items())
    disagreements = wins + losses
    p = min(1., 2 * sum(comb(disagreements, i) for i in range(min(wins, losses)+1)) / 2**disagreements)
    return {"hybrid_only": wins, "adp_only": losses, "mcnemar_p": p, "n": len(a)}


def aggregate_audit(rows):
    buckets = defaultdict(lambda: defaultdict(list))
    for e in rows.values():
        for chunk in e["metrics"]:
            for metric, value in chunk.items():
                if value is not None:
                    for label in ("all", "success" if e["success"] else "failure"):
                        buckets[label][metric].append(value)
    return {label: {m: {"mean": mean(values), "n": len(values)} for m, values in metrics.items()}
            for label, metrics in buckets.items()}


def latency_entries():
    out = {}
    for path in (ROOT / "raw/latency").glob("*/latency.json"):
        entry = json.loads(path.read_text())
        assert all(entry[k] for k in ("one_encoding_verified", "released_adp_masks_verified", "reference_actions_verified"))
        out[entry["suite"]] = {method: {"mean": mean(values), "sd": stdev(values), "trials": values}
                               for method, values in entry["times_ms"].items()}
    return out


def show(entry):
    return f'{entry["successes"]}/{entry["n"]}' if entry["n"] else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--partition", nargs=5, metavar=("METHOD", "DIR", "TASKS", "GPU", "SUITE"))
    args = parser.parse_args()
    if args.partition:
        method, folder, tasks, gpu, suite = args.partition
        try:
            if method == "latency":
                entry = json.loads((Path(folder) / "latency.json").read_text())
                assert entry["suite"] == suite and entry["gpu"] == int(gpu)
                assert entry["one_encoding_verified"] and entry["released_adp_masks_verified"]
            else:
                for task in map(int, tasks.split(",")):
                    checked_task(Path(folder) / f"task_{task}.json", task, int(gpu), suite)
        except (OSError, ValueError, AssertionError, KeyError):
            raise SystemExit(1)
        return
    primary = {m.directory: load(MAIN / "raw", m.directory) for m in MAIN_METHODS}
    adp, hybrid = (primary[method] for method in ("adp_capped", "dual30_fixed_hybrid_capped"))
    assert len(adp) == 1500 and len(hybrid) == 1500 and sum(e["success"] for e in adp.values()) == 1452
    paired = paireffects(hybrid, adp)
    if args.gate:
        assert (MAIN / "status_capped_hybrid.txt").read_text().strip() == "complete"
        print(f'Hybrid {sum(e["success"] for e in hybrid.values())}/1500, ADP 1452/1500, '
              f'discordant hybrid/ADP {paired["hybrid_only"]}/{paired["adp_only"]}', flush=True)
        if paired["hybrid_only"] <= paired["adp_only"]:
            raise SystemExit(1)
        return
    extra = {m.directory: load(ROOT / "raw", m.directory) for m in CONTROLS}
    gates = {m.directory: load(MAIN / "raw", m.directory) for m in GATE_FOLLOWUP}
    ablations = {m.directory: load(ROOT / "raw", m.directory) for m in GOAL_ABLATIONS}
    report = {
        "uncapped": {name: stats(rows) for name, rows in gates.items()},
        "uncapped_paired": paireffects(gates[GATE_FOLLOWUP[1].directory], gates[GATE_FOLLOWUP[0].directory])
                          if all(len(rows) == 1500 for rows in gates.values()) else None,
        "goal_ablations": {name: stats(rows) for name, rows in ablations.items()},
        "main": {name: stats(rows) for name, rows in primary.items()},
        "heldout": {name: stats(rows, 2) for name, rows in primary.items()},
        "paired": paired,
        "controls": {name: stats(rows) for name, rows in extra.items()},
        "latency": latency_entries(),
        "audit": aggregate_audit(extra["scorer_audit"]),
    }
    atomic(ROOT / "evidence.json", json.dumps(report, indent=2) + "\n")
    table = ["# Resubmission v2 experiment records", "",
             "Whole-task assignments on GPUs 2–5 match the main evaluation. Partial rows show the episodes saved so far.",
             "", "| Method | Spatial | Object | Goal | Overall | Tokens removed |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in (*MAIN_METHODS, *CONTROLS):
        by_suite = (report["main"] | report["controls"])[m.directory]
        total = by_suite["total"]
        reduction = f'{100*(1-total["kept"]/(512*total["chunks"])):.2f}%' if total["chunks"] else "—"
        table.append("| " + " | ".join([m.label, *(show(by_suite[s]) for s in (*SUITES, "total")), reduction]) + " |")
    table += ["", "## Uncapped follow-up", "", "| Method | Spatial | Object | Goal | Overall | Tokens removed |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in GATE_FOLLOWUP:
        by_suite = report["uncapped"][method.directory]
        total = by_suite["total"]
        removed = f'{100*(1-total["kept"]/(512*total["chunks"])):.2f}%' if total["chunks"] else "—"
        table.append("| " + " | ".join([method.label, *(show(by_suite[s]) for s in (*SUITES, "total")), removed]) + " |")
    table += ["", "## Capped hybrid Goal scorer ablations", "", "| Variant | Goal |",
              "| --- | ---: |", f'| Full hybrid | {show(report["main"]["dual30_fixed_hybrid_capped"]["goal"])} |']
    for method in GOAL_ABLATIONS:
        table.append(f'| {method.label} | {show(report["goal_ablations"][method.directory]["goal"])} |')
    table += ["", f'Hybrid-only successes {paired["hybrid_only"]}. ADP-only successes {paired["adp_only"]}. '
              f'Two-sided exact McNemar p = {paired["mcnemar_p"]:.3f}.', "", "## Timing audit", "",
              f'{len(report["latency"])}/3 suites completed the single-encoding checks.', ""]
    atomic(ROOT / "RESULTS.md", "\n".join(table))


if __name__ == "__main__":
    main()
