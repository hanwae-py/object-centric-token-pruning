#!/usr/bin/env python3
"""Run LIBERO episodes with the new agent scorer and frozen wrist scorer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from model import GoalPriorityMLP
from record_goal_task3 import Capture, HOOKS, load_reference
from run_partition import NO_GATE_LABELS, REVISIONS, ROOT, TaskRecorder, compile_evaluator
from selector import BUDGET, HEADS, V3_HEADS, select


METHOD = "dual30_fixed"
NEW_CAPPED_RESULT = "dual30_fixed_new_agent_capped"
V3_CAPPED_RESULT = "dual30_fixed_agent_v3_capped"
HYBRID_CAPPED_RESULT = "dual30_fixed_hybrid_capped"
HYBRID_UNCAPPED_RESULT = "dual30_fixed_hybrid_uncapped"
WRIST_SHA = "297b826d9cddabbfb77792ac012b56a43d79a1496ecfeb759b0155eeebc41cbc"


class CaptureEpisodes:
    def __init__(self, output, references, jobs):
        self.captures = {}
        self.active = None
        for task, selected in jobs.items():
            folder = output / f"task_{task:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            self.captures[task] = Capture(folder, references[task], selected, "goal", task)

    def start(self, task, init, offset):
        self.active = self.captures[task]
        self.active.start(task, init, offset)

    def inference_input(self, *args):
        self.active.inference_input(*args)

    def mask(self, *args):
        self.active.mask(*args)

    def frame(self, *args):
        self.active.frame(*args)

    def finish(self, *args):
        self.active.finish(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--full-suite", action="store_true", help="Record all 50 init outcomes per assigned task")
    parser.add_argument("--suite", choices=REVISIONS, default="goal")
    parser.add_argument("--shared-checkpoint", action="store_true")
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--capped", action="store_true")
    gate.add_argument("--no-gate", action="store_true")
    parser.add_argument("--omit-goal-role", choices=HEADS)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--agent-v3", action="store_true")
    variant.add_argument("--hybrid-goal", action="store_true")
    assignments = parser.add_mutually_exclusive_group(required=True)
    assignments.add_argument("--plan", type=Path)
    assignments.add_argument("--task-ids", help="Comma-separated task IDs for a full-suite partition")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.full_suite and args.references is None:
        parser.error("--references is required when replaying recorded failures")
    if not args.full_suite and (args.capped or args.task_ids or args.suite != "goal"):
        parser.error("The capped gate, task lists, and other suites require --full-suite")
    if args.agent_v3 and not (args.full_suite and args.capped):
        parser.error("The v3 benchmark requires --full-suite and --capped")
    if args.hybrid_goal and not (args.full_suite and args.suite == "goal"):
        parser.error("The hybrid Goal partition requires --full-suite and --suite goal")
    if args.no_gate and not args.hybrid_goal:
        parser.error("--no-gate requires the full-suite hybrid Goal partition")
    if args.shared_checkpoint and not args.hybrid_goal:
        parser.error("Shared-checkpoint replay requires --hybrid-goal")
    if args.omit_goal_role and not (args.hybrid_goal and args.capped):
        parser.error("A Goal role ablation requires the capped hybrid Goal partition")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = {}
    if args.task_ids:
        task_ids = [int(value) for value in args.task_ids.split(",")]
        if sorted(set(task_ids)) != task_ids or not set(task_ids) <= set(range(10)):
            parser.error("Task IDs must be sorted, unique, and within 0–9")
        jobs = {task: list(range(50)) for task in task_ids}
    else:
        plan = json.loads(args.plan.read_text())
        for job in plan[str(args.worker)]:
            jobs.setdefault(job["task"], []).append(job["init"])
    if args.full_suite:
        for task, inits in jobs.items():
            if inits != list(range(50)):
                raise ValueError(f"Expected all 50 inits for task {task}")
        jobs = {task: inits for task, inits in jobs.items() if not (args.out / f"task_{task}.json").exists()}
        if not jobs:
            return

    wrist_checkpoint = ROOT / "pruning/wrist_mlp.pt"
    if hashlib.sha256(wrist_checkpoint.read_bytes()).hexdigest() != WRIST_SHA:
        raise RuntimeError("The original wrist scorer hash has changed")
    checkpoint = f"moojink/openvla-7b-oft-finetuned-libero-{args.suite}"
    if args.shared_checkpoint:
        from run_partition import SHARED_CKPT, SHARED_REVISION
        checkpoint, revision = SHARED_CKPT, SHARED_REVISION
    else:
        revision = REVISIONS[args.suite]
    cached = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")) / ("models--" + checkpoint.replace("/", "--"))
    if (cached / "refs/main").read_text().strip() != revision:
        raise RuntimeError(f"The checkpoint revision for {checkpoint} has changed")
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    required_heads = V3_HEADS if args.agent_v3 else HEADS
    if tuple(weights["heads"]) != required_heads or weights["view"] != "agent" or weights["budget"] != BUDGET:
        raise ValueError("Expected the new 62-patch agent scorer")
    if args.agent_v3 and weights.get("variant") != "goal_only_oracle_update_v3":
        raise ValueError("Expected the v3 checkpoint trained with the Goal-only oracle update")
    thresholds = np.asarray(weights["thresholds"])

    def choose_agent(logits):
        if args.agent_v3 and args.suite != "goal":
            keep = torch.zeros(256, dtype=torch.bool, device=logits.device)
            keep[torch.topk(logits[:, 0], BUDGET).indices] = True
            return keep
        if args.agent_v3:
            logits = logits[:, 1:]
        probability = logits.float().sigmoid().cpu().numpy()
        keep = select(probability, thresholds, omit=args.omit_goal_role)
        if keep.sum() != 62:
            raise RuntimeError(f"The agent selector returned {int(keep.sum())} patches instead of 62")
        return torch.as_tensor(keep, device=logits.device)

    replacements = {} if args.full_suite else dict(HOOKS)
    replacements['agent_ckpt = torch.load(AGENT_MLP_PT, map_location="cuda")'] = 'agent_ckpt = new_agent_weights'
    replacements['amlp = PruneMLP(agent_ckpt["in_dim"], agent_ckpt["hidden"]).to("cuda").eval()'] = (
        'amlp = AgentMLP(agent_ckpt["in_dim"], agent_ckpt["hidden"], heads=agent_ckpt["heads"]).to("cuda").eval()'
    )
    replacements['topk_mask(a_scores, 62), topk_mask(w_scores, 92)'] = 'choose_agent(a_scores), topk_mask(w_scores, 92)'
    evaluator_method = "dual30_fixed_capped" if args.capped else METHOD
    path, code = compile_evaluator(evaluator_method, replacements, no_gate=args.no_gate)
    capture = None
    if args.full_suite:
        output_method = V3_CAPPED_RESULT if args.agent_v3 else NEW_CAPPED_RESULT if args.capped else METHOD
        if args.hybrid_goal:
            output_method = HYBRID_CAPPED_RESULT if args.capped else HYBRID_UNCAPPED_RESULT
        if args.no_gate:
            output_method = NO_GATE_LABELS[evaluator_method]
        if args.omit_goal_role:
            output_method = f"hybrid_without_{args.omit_goal_role}"
        task_recorder = TaskRecorder(SimpleNamespace(method=evaluator_method,
                                                     output_method=output_method,
                                                     suite=args.suite, gpu=args.worker, outdir=args.out,
                                                     shared_checkpoint=args.shared_checkpoint, no_gate=args.no_gate))

        def record(task, init, success, tokens, seconds):
            task_recorder(task, init, success, tokens, seconds)
            if (init + 1) % 10 == 0:
                print(f"Task {task}: completed {init + 1}/50", flush=True)

    else:
        references = {}
        for task, inits in jobs.items():
            path = args.references / f"task_{task}.json"
            original_gpu = json.loads(path.read_text())["gpu"]
            references[task] = load_reference(path, "goal", task, original_gpu)
            if any(references[task][init]["success"] for init in inits):
                raise ValueError(f"Plan includes an originally successful initialization for task {task}")
        capture = CaptureEpisodes(args.out, references, jobs)

        def record(*args):
            pass
    sys.argv = [str(path), "--methods", METHOD, "--suites", args.suite, "--tasks", str(len(jobs)),
                "--trials", "50", "--outdir", str(args.out), "--progress", str(args.out / "progress.md"),
                "--checkpoint-mode", "combined" if args.shared_checkpoint else "persuite", "--checkpoint", checkpoint]
    print(f"GPU {args.worker}: {jobs}", flush=True)
    try:
        exec(code, {"__name__": "__main__", "__file__": str(path), "selected_tasks": sorted(jobs),
                    "replay_inits": jobs.__getitem__, "capture": capture, "record": record,
                    "AgentMLP": GoalPriorityMLP, "new_agent_weights": weights, "choose_agent": choose_agent})
    finally:
        if capture is not None:
            for recorder in capture.captures.values():
                if recorder.writer is not None:
                    recorder.writer.close()


if __name__ == "__main__":
    main()
