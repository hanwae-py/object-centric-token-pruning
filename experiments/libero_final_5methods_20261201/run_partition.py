#!/usr/bin/env python3
"""Run a frozen LIBERO evaluator on a subset of tasks and save each task."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(os.environ.get("OFT_BASE", "/workspace/openvla_oft"))
ADP_ROOT = ROOT / "VLA-ADP"
EVAL_DIR = ROOT / "pruning/eval"
ADP_SOURCE = ADP_ROOT / "experiments/robot/libero/run_libero_eval_prune_v2.py"
MLP_SOURCE = EVAL_DIR / "sr_mlp_variants_50t.py"
UNPRUNED_SOURCE = EVAL_DIR / "sr_speed_all.py"
HASHES = {
    ADP_SOURCE: "d905911e273cd0008cebb0254d9b2c3190069b6b6697b80b71142af0cd90e9c6",
    MLP_SOURCE: "4fb74a09b5005a9306fa9591f4f50fe5103e4a1fdd243b08f9f8308eb059eb33",
    UNPRUNED_SOURCE: "5572b6d36ef4df4c0e1a2335564b5a5058f5296cf56a9ae4794848a0a7a5a974",
}
REVISIONS = {
    "spatial": "6d0231af0e48c5985f1ff86908f4674b84bc049b",
    "object": "4c89574e1c538b6c102f43f0526d60a9d3650148",
    "goal": "c2d0f9fbbd82674683b397ff923168a12f6a307b",
}
SHARED_CKPT = "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"
SHARED_REVISION = "638918f3d1c2e43a39a8a20772bdb8b91835e4b7"
LONG_CKPT = "moojink/openvla-7b-oft-finetuned-libero-10"
LONG_REVISION = "95220f9a3421a7ff12d4218e73d09ade830fa9a3"
METHODS = {
    "unpruned": ("Unpruned OpenVLA-OFT", "—", 256, 256),
    "adp_capped": ("ADP Dual-30", "Capped at 3", 62, 92),
    "dual30_fixed_capped": ("Ours Dual-30 fixed", "Capped at 3", 62, 92),
    "adp_uncapped": ("ADP Dual-30", "Uncapped", 62, 92),
    "dual30_fixed": ("Ours Dual-30 fixed", "Uncapped", 62, 92),
    "dual40_fixed": ("Ours Dual-40 fixed", "Uncapped", 82, 123),
    "dual40_fixed_capped": ("Ours Dual-40 fixed", "Capped at 3", 82, 123),
}
MLP_CAPPED_METHODS = {"dual30_fixed_capped": "dual30_fixed", "dual40_fixed_capped": "dual40_fixed"}
NO_GATE_LABELS = {"adp_uncapped": "adp_no_gate", "dual30_fixed": "dual30_fixed_hybrid_no_gate"}
DYNAMIC_BUDGETS = {"dual30_dynamic": (154, 77), "dual40_dynamic": (205, 102)}


def evaluator(method):
    if method.startswith("adp_"):
        return ADP_SOURCE, {
            'range(min(task_suite.n_tasks, int(__import__("os").environ.get("ADP_MAX_TASKS", task_suite.n_tasks))))':
                "selected_tasks",
            "            total_episodes += 1":
                '            record(task_id, episode_idx, success, _SPEED["kept"], _SPEED["t_fwd"])\n'
                "            total_episodes += 1",
        }
    if method == "unpruned":
        return UNPRUNED_SOURCE, {
            "for tid in range(args.first, last):": "for tid in selected_tasks:",
            "                    oc.append(bool(ok))":
                '                    record(tid, tr, ok, tmeter["nkept"], tmeter["t_fwd"])\n'
                "                    oc.append(bool(ok))",
        }
    replacements = {
        "for task_id in range(args.tasks):": "for task_id in selected_tasks:",
        "                outcomes.append(bool(ok))":
            '                record(task_id, trial, ok, meter["tokens"], meter["seconds"])\n'
            "                outcomes.append(bool(ok))",
    }
    if method in MLP_CAPPED_METHODS:
        replacements["AdpGate(window=3, initial_state=0)"] = (
            "AdpGate(window=3, initial_state=0, limit_consecutive_pruned=True, max_consecutive_pruned=3)"
        )
    return MLP_SOURCE, replacements


def compile_evaluator(method, additional_replacements=None, *, no_gate=False):
    path, replacements = evaluator(method)
    if no_gate:
        if method not in NO_GATE_LABELS:
            raise ValueError(f"No-gate Dual-30 is unavailable for {method}")
        if path == ADP_SOURCE:
            replacements["    _load_qk_config_from_json_if_any(cfg)"] = (
                "    _load_qk_config_from_json_if_any(cfg)\n"
                "    cfg.use_dynamic_visual_strategy = False\n"
                "    cfg.qk_keep_enabled = True"
            )
        else:
            replacements["None if method == \"agent_nogate\" else AdpGate(window=3, initial_state=0)"] = "None"
    if additional_replacements:
        replacements.update(additional_replacements)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != HASHES[path]:
        raise RuntimeError(f"Frozen evaluator changed: {path}")
    updated = source.decode()
    for old, new in replacements.items():
        if updated.count(old) != 1:
            raise RuntimeError(f"Expected one match in {path}: {old}")
        updated = updated.replace(old, new)
    return path, compile(updated, str(path), "exec")


def check_runtime():
    for method in (*METHODS, *DYNAMIC_BUDGETS):
        compile_evaluator(method)
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    for suite, revision in REVISIONS.items():
        repo = cache / f"models--moojink--openvla-7b-oft-finetuned-libero-{suite}"
        if (repo / "refs/main").read_text().strip() != revision:
            raise RuntimeError(f"Cached revision has changed for {suite}")
        model = repo / "snapshots" / revision
        if len([shard for shard in model.glob("model-*.safetensors") if shard.is_file()]) != 4:
            raise RuntimeError(f"Missing weights for {suite}")
        print(suite, revision)


def check_common_checkpoint(checkpoint, revision, directory, training_step):
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")) / ("models--" + checkpoint.replace("/", "--"))
    if (cache / "refs/main").read_text().strip() != revision:
        raise RuntimeError(f"The revision of {checkpoint} has changed")
    snapshot = cache / "snapshots" / revision
    adp = ROOT / directory
    files = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    files += [f"action_head--{training_step}_checkpoint.pt", f"proprio_projector--{training_step}_checkpoint.pt",
              "dataset_statistics.json"]
    for name in files:
        if not (snapshot / name).resolve(strict=True).samefile((adp / name).resolve(strict=True)):
            raise RuntimeError(f"ADP and hybrid do not reference the same checkpoint file: {name}")
    if (adp / "modeling_prismatic.py").read_bytes() != (ROOT / "adp_ckpt_goal/modeling_prismatic.py").read_bytes():
        raise RuntimeError(f"ADP model code for {checkpoint} differs from the Goal specialist ADP code")
    print("Checkpoint", checkpoint, revision, flush=True)


def checkpoint_revision(suite, shared):
    if shared:
        return SHARED_REVISION
    return LONG_REVISION if suite == "long" else REVISIONS[suite]


class TaskRecorder:
    def __init__(self, args):
        self.args = args
        self.fallback = None
        if args.method in DYNAMIC_BUDGETS:
            self.keep, wrist_cap = DYNAMIC_BUDGETS[args.method]
            self.fallback = 256 + wrist_cap
            self.allowed = {512, self.keep, self.fallback}
        else:
            self.keep = sum(METHODS[args.method][2:])
            self.allowed = {self.keep} if getattr(args, "no_gate", False) else {self.keep, 512}
        self.offset = 0
        self.episodes = []

    def __call__(self, task, init, success, tokens, seconds):
        kept = [int(value) for value in tokens[self.offset:]]
        elapsed = [float(value) for value in seconds[self.offset:]]
        if init != len(self.episodes) or len(kept) != len(elapsed) or not kept:
            raise RuntimeError(f"Inconsistent episode record at {task}/{init}")
        if set(kept) - self.allowed:
            raise RuntimeError(f"Unexpected visual token budget at {task}/{init}: {set(kept)}")
        validate_adp_cap = self.args.method == "adp_capped" and (
            self.args.suite == "long" or getattr(self.args, "shared_checkpoint", False)
        )
        if self.args.method in MLP_CAPPED_METHODS or validate_adp_cap:
            streak = 0
            for value in kept:
                streak = streak + 1 if value == self.keep else 0
                if streak > 3:
                    raise RuntimeError(f"Pruning cap exceeded at {task}/{init}")
        self.offset += len(kept)
        episode = {"init_id": init, "success": bool(success), "chunks": len(kept),
                   "tokens_removed": 512 * len(kept) - sum(kept), "policy_seconds": sum(elapsed)}
        if self.fallback is not None:
            episode.update(pruned_chunks=len(kept) - kept.count(512), fallback_chunks=kept.count(self.fallback))
        self.episodes.append(episode)
        if init == 49:
            args = self.args
            path = args.outdir / f"task_{task}.json"
            temporary = path.with_suffix(".next")
            temporary.write_text(json.dumps({"method": getattr(args, "output_method", args.method),
                                             "suite": args.suite, "gpu": args.gpu,
                                             "task_id": task,
                                             "checkpoint_revision": checkpoint_revision(args.suite, getattr(args, "shared_checkpoint", False)),
                                             "episodes": self.episodes}, indent=2) + "\n")
            temporary.replace(path)
            print(f"Saved {path}: {sum(e['success'] for e in self.episodes)}/50", flush=True)
            self.episodes = []


def main():
    if sys.argv[1:] == ["--preflight"]:
        check_runtime()
        return
    if sys.argv[1:] == ["--preflight-no-gate"]:
        for method in NO_GATE_LABELS:
            compile_evaluator(method, no_gate=True)
        print("Both no-gate Dual-30 evaluator variants compiled", flush=True)
        return
    if sys.argv[1:] == ["--preflight-shared"]:
        check_common_checkpoint(SHARED_CKPT, SHARED_REVISION, "adp_ckpt_combined", 300000)
        return
    if sys.argv[1:] == ["--preflight-long"]:
        check_common_checkpoint(LONG_CKPT, LONG_REVISION, "adp_ckpt_10", 150000)
        goal_config = json.loads((ADP_ROOT / "cfg_goal_50t.json").read_text())
        long_config = json.loads((ADP_ROOT / "cfg_10_50t.json").read_text())
        if long_config != {**goal_config, "task_suite_name": "libero_10"}:
            raise RuntimeError("LIBERO-Long uses a different ADP gate or token configuration")
        print("LIBERO-Long ADP config matches the Table 1 gate, allocation, and init count", flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, *DYNAMIC_BUDGETS), required=True)
    hybrid_labels = {"dual30_fixed_hybrid_capped": "dual30_fixed_capped",
                     "dual30_fixed_hybrid_uncapped": "dual30_fixed"}
    parser.add_argument("--output-method", choices=hybrid_labels)
    parser.add_argument("--suite", choices=(*REVISIONS, "long"), required=True)
    parser.add_argument("--gpu", type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--shared-checkpoint", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    args = parser.parse_args()
    if args.output_method and (args.method != hybrid_labels[args.output_method] or args.suite == "goal"):
        parser.error("The hybrid record label is for the matching original Spatial/Object partitions")
    if args.no_gate:
        if args.method not in NO_GATE_LABELS or args.output_method:
            parser.error("--no-gate requires the uncapped ADP or fixed Dual-30 evaluator")
        args.output_method = NO_GATE_LABELS[args.method]
    elif args.output_method is None:
        args.output_method = args.method
    tasks = tuple(map(int, args.task_ids.split(",")))
    if sorted(set(tasks)) != list(tasks) or not set(tasks) <= set(range(10)):
        parser.error("Task IDs must be distinct, ascending, and between 0 and 9.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    path, code = compile_evaluator(args.method, no_gate=args.no_gate)
    suite_name = "10" if args.suite == "long" else args.suite
    if path == ADP_SOURCE:
        checkpoint = ROOT / ("adp_ckpt_combined" if args.shared_checkpoint else f"adp_ckpt_{suite_name}")
        argv = ["--pretrained_checkpoint", str(checkpoint),
                "--task_suite_name", f"libero_{suite_name}",
                "--qk_config_json", str(ADP_ROOT / f"cfg_{suite_name}_50t.json"),
                "--local_log_dir", str(args.outdir),
                "--limit_consecutive_pruned_enabled", str(args.method == "adp_capped")]
    else:
        argv = ["--suites", args.suite, "--tasks", str(len(tasks)), "--trials", "50",
                "--checkpoint-mode", "combined" if args.shared_checkpoint else "persuite"]
        if path == MLP_SOURCE:
            mlp_method = MLP_CAPPED_METHODS.get(args.method, args.method)
            argv += ["--methods", mlp_method, "--outdir", str(args.outdir),
                     "--progress", str(args.outdir / "progress.md"),
                     "--checkpoint", SHARED_CKPT if args.shared_checkpoint else f"moojink/openvla-7b-oft-finetuned-libero-{suite_name}"]
        else:
            argv += ["--methods", "none", "--outfile", str(args.outdir / "unpruned.json")]
    sys.argv = [str(path), *argv]
    print(f"{args.method} / {args.suite} / GPU {args.gpu} / tasks {tasks}", flush=True)
    exec(code, {"__name__": "__main__", "__file__": str(path),
                "selected_tasks": tasks, "record": TaskRecorder(args)})


if __name__ == "__main__":
    main()
