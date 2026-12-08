#!/usr/bin/env python3
"""50-init deployable-MLP evaluation for all six Ours variants.

Each requested method is saved atomically as soon as it completes.  The two frozen
scorers are reused for every variant; only the gate and token-allocation rule change.
"""

import argparse
from collections import Counter
import json
import os
import os.path as osp
import sys
import time
from datetime import datetime, timezone

os.environ["MUJOCO_GL"] = "egl"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# The current container has a newer diffusers import-time check than the frozen
# OFT environment. Diffusion is disabled for these L1-head evaluations.
os.environ["_CHECK_PEFT"] = "0"

_PRUNE = osp.dirname(osp.dirname(osp.abspath(__file__)))
for _d in ("lib", "eval", "video", "mlp", "analysis", "viz", "bench"):
    _p = osp.join(_PRUNE, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
BASE = os.environ.get("OFT_BASE") or osp.dirname(_PRUNE)
sys.path[:0] = [osp.join(BASE, "repo"), osp.join(BASE, "LIBERO"), _PRUNE]

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import torch  # noqa: E402

tf.config.set_visible_devices([], "GPU")
_torch_load = torch.load
torch.load = lambda *a, **k: (k.setdefault("weights_only", False), _torch_load(*a, **k))[1]

from libero.libero import benchmark  # noqa: E402
from experiments.robot.libero.libero_utils import (  # noqa: E402
    get_libero_dummy_action, get_libero_env, get_libero_image,
    get_libero_wrist_image, quat2axisangle,
)
from experiments.robot.openvla_utils import resize_image_for_policy  # noqa: E402
from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action  # noqa: E402
from prismatic.vla.constants import IGNORE_INDEX  # noqa: E402
from adp_gate import AdpGate  # noqa: E402
from oft_infer import COMBINED_CKPT, SUITES, build_cfg, load_oft  # noqa: E402
from prune_forward import EMPTY_TOKEN, build_inputs  # noqa: E402
from train_prune_mlp import PruneMLP  # noqa: E402
from video_ours_waist_gate import dilate_patches  # noqa: E402

SUITE2NAME = {
    "spatial": "libero_spatial", "object": "libero_object",
    "goal": "libero_goal", "long": "libero_10",
}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
AGENT_MLP_PT = osp.join(_PRUNE, "prune_mlp.pt")
WRIST_MLP_PT = osp.join(_PRUNE, "wrist_mlp.pt")
DEFAULT_OUTDIR = osp.join(_PRUNE, "portable_results", "data", "50t_mlp")
GRID, HALO = 16, 2

METHODS = (
    "agent_g", "agent_nogate", "dual30_dynamic",
    "dual40_dynamic", "dual30_fixed", "dual40_fixed",
)
DISPLAY = {
    "agent_g": "Ours-Agent (MLP)",
    "agent_nogate": "Ours-Agent-NoGate (MLP)",
    "dual30_dynamic": "Ours-Dual (MLP)",
    "dual40_dynamic": "Ours-Dual-40 (MLP)",
    "dual30_fixed": "Ours-Dual-AdpSplit (MLP)",
    "dual40_fixed": "Ours-Dual-AdpSplit-40 (MLP)",
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def topk_mask(scores, k):
    mask = torch.zeros(256, dtype=torch.bool, device=scores.device)
    if k > 0:
        mask[torch.topk(scores, min(int(k), 256)).indices] = True
    return mask


def capped_wrist_mask(w_scores, threshold, cap=None):
    """Threshold the learned object mask, add its halo, and optionally cap it."""
    prob = torch.sigmoid(w_scores).detach().cpu().numpy()
    raw = (prob >= threshold).reshape(GRID, GRID)
    expanded = dilate_patches(raw, HALO).reshape(-1)
    idx = np.flatnonzero(expanded)
    if cap is not None and len(idx) > cap:
        order = np.argsort(-prob[idx], kind="stable")[:cap]
        keep = np.zeros(256, dtype=bool)
        keep[idx[order]] = True
        return torch.from_numpy(keep).to(w_scores.device)
    return torch.from_numpy(expanded.astype(bool)).to(w_scores.device)


def make_keep_mask(method, gate_state, a_scores, w_scores, w_threshold):
    gated = method != "agent_nogate"
    if gated and gate_state == 0:
        return torch.ones(512, dtype=torch.bool, device=a_scores.device)

    if method in ("agent_g", "agent_nogate"):
        return torch.cat((topk_mask(a_scores, 77), torch.ones(256, dtype=torch.bool, device=a_scores.device)))

    if method == "dual30_fixed":
        return torch.cat((topk_mask(a_scores, 62), topk_mask(w_scores, 92)))
    if method == "dual40_fixed":
        return torch.cat((topk_mask(a_scores, 82), topk_mask(w_scores, 123)))

    total, wrist_cap, fallback_agent = ((154, 77, 77) if method == "dual30_dynamic" else (205, 102, 102))
    wrist = capped_wrist_mask(w_scores, w_threshold, wrist_cap)
    nw = int(wrist.sum().item())
    if nw == 0:
        return torch.cat((topk_mask(a_scores, fallback_agent), torch.ones(256, dtype=torch.bool, device=a_scores.device)))
    return torch.cat((topk_mask(a_scores, max(0, total - nw)), wrist))


@torch.inference_mode()
def predict_variant(vla, inputs, amlp, wmlp, wthr, method, gate_state, proprio, pp, ah, unnorm_key):
    input_ids = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    attention_mask = inputs["attention_mask"]
    if not torch.all(input_ids[:, -1] == EMPTY_TOKEN):
        eos = torch.tensor([[EMPTY_TOKEN]], dtype=torch.long, device=input_ids.device)
        input_ids = torch.cat((input_ids, eos), dim=1)
    labels = input_ids.clone()
    labels[:] = IGNORE_INDEX
    num_prompt_tokens = input_ids.shape[-1] - 1
    input_ids, attention_mask = vla._prepare_input_for_action_prediction(input_ids, attention_mask)
    labels = vla._prepare_labels_for_action_prediction(labels, input_ids)
    input_embeddings = vla.get_input_embeddings()(input_ids)
    all_actions_mask = vla._process_action_masks(labels)
    language_embeddings = input_embeddings[~all_actions_mask].reshape(
        input_embeddings.shape[0], -1, input_embeddings.shape[2]
    )
    patches = vla._process_vision_features(pixel_values, language_embeddings, use_film=False)
    a_scores = amlp(patches[0, :256].float())
    w_scores = wmlp(patches[0, 256:].float())
    keep = make_keep_mask(method, gate_state, a_scores, w_scores, wthr)
    patches = patches[:, torch.nonzero(keep, as_tuple=False).squeeze(-1), :]
    num_kept = int(keep.sum().item())
    use_proprio = pp is not None and proprio is not None
    if use_proprio:
        prop = torch.as_tensor(proprio).to(patches.device, dtype=patches.dtype)
        patches = vla._process_proprio_features(patches, prop, pp)
    num_patches = num_kept + int(use_proprio)
    normalized_actions, _ = vla._regression_or_discrete_prediction(
        input_embeddings, all_actions_mask, patches, attention_mask, labels,
        num_patches, num_prompt_tokens, ah,
    )
    return vla._unnormalize_actions(normalized_actions, unnorm_key), num_kept


def build_step(obs):
    return {
        "image": resize_image_for_policy(get_libero_image(obs), 224),
        "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
        "state": np.concatenate((
            obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )).astype(np.float32),
    }


def run_episode(env, cfg, vla, proc, ah, pp, amlp, wmlp, wthr, method, init, instruction, max_steps, meter):
    env.reset()
    obs = env.set_init_state(init)
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
    gate = None if method == "agent_nogate" else AdpGate(window=3, initial_state=0)
    steps = 0
    while steps < max_steps:
        step = build_step(obs)
        gate_state = 1 if gate is None else gate.state()
        if gate is not None:
            gate.observe(obs["robot0_eef_pos"])
        inputs, proprio = build_inputs(cfg, vla, proc, step, instruction)
        sync()
        start = time.perf_counter()
        actions, kept = predict_variant(
            vla, inputs, amlp, wmlp, wthr, method, gate_state,
            proprio, pp, ah, cfg.unnorm_key,
        )
        sync()
        meter["seconds"].append(time.perf_counter() - start)
        meter["tokens"].append(kept)
        actions = invert_gripper_action(normalize_gripper_action(np.stack(actions), binarize=True))
        success = False
        for action in actions:
            obs, _, done, _ = env.step(action.tolist())
            steps += 1
            if gate is not None:
                gate.observe(obs["robot0_eef_pos"])
            if done:
                success = True
                break
            if steps >= max_steps:
                break
        if gate is not None:
            gate.close_and_decide()
        if success:
            return True, steps
    return False, steps


def atomic_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(value, handle, indent=2)
    os.replace(tmp, path)


def write_progress(path, completed):
    lines = ["# MLP 50-init progress", "", f"Updated: {datetime.now(timezone.utc).isoformat()}", "",
             "| Method | Status | Overall | Mean tokens | Mean latency |", "| --- | --- | ---: | ---: | ---: |"]
    for item in completed:
        lines.append(
            f"| {item['display_name']} | Complete | {item['overall'][0]}/{item['overall'][1]} "
            f"({100*item['overall'][0]/item['overall'][1]:.1f}%) | {item['speed']['mean_tokens']:.1f} | "
            f"{item['speed']['mean_latency_ms']:.1f} ms |"
        )
    with open(path + ".tmp", "w") as handle:
        handle.write("\n".join(lines) + "\n")
    os.replace(path + ".tmp", path)


def evaluate_method(method, args, cfg, vla, proc, ah, pp, amlp, wmlp, wthr):
    started = time.time()
    suite_results, details = {}, {}
    meter = {"seconds": [], "tokens": []}
    for suite in args.suites:
        cfg.suite = suite
        cfg.dataset_subdir = SUITES[suite][1]
        cfg.unnorm_key = SUITES[suite][1]
        bench = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
        successes = attempts = 0
        details[suite] = {}
        for task_id in range(args.tasks):
            task = bench.get_task(task_id)
            inits = bench.get_task_init_states(task_id)
            env, _ = get_libero_env(task, "openvla", resolution=256)
            outcomes, step_counts = [], []
            for trial in range(args.trials):
                ok, steps = run_episode(
                    env, cfg, vla, proc, ah, pp, amlp, wmlp, wthr, method,
                    inits[trial % len(inits)], task.language, MAX_STEPS[suite], meter,
                )
                outcomes.append(bool(ok))
                step_counts.append(int(steps))
                successes += int(ok)
                attempts += 1
            env.close()
            details[suite][str(task_id)] = {"outcomes": outcomes, "steps": step_counts}
            pattern = "".join("T" if value else "F" for value in outcomes)
            print(
                f"[{method}/{suite}/task{task_id}] {sum(outcomes)}/{len(outcomes)} "
                f"({successes}/{attempts}) inits={pattern}", flush=True,
            )
        suite_results[suite] = [successes, attempts]

    tokens = np.asarray(meter["tokens"], dtype=np.int64)
    seconds = np.asarray(meter["seconds"], dtype=np.float64)
    pruned = tokens < 512
    overall = [sum(x[0] for x in suite_results.values()), sum(x[1] for x in suite_results.values())]
    return {
        "schema_version": 1,
        "method": method,
        "display_name": DISPLAY[method],
        "config": {
            "checkpoint": args.checkpoint, "checkpoint_mode": args.checkpoint_mode,
            "agent_mlp": AGENT_MLP_PT,
            "wrist_mlp": WRIST_MLP_PT, "suites": args.suites,
            "tasks": args.tasks, "trials": args.trials,
            "canonical_inits": f"0..{args.trials - 1}",
            "gate": "none" if method == "agent_nogate" else "adjacent/extrema w=3 net, no streak cap",
        },
        "per_suite": suite_results,
        "overall": overall,
        "per_task_init": details,
        "speed": {
            "n_chunks": int(tokens.size),
            "mean_tokens": float(tokens.mean()),
            "mean_latency_ms": float(1000 * seconds.mean()),
            "pruned_chunks": int(pruned.sum()),
            "pruned_mean_tokens": float(tokens[pruned].mean()) if pruned.any() else None,
            "pruned_mean_latency_ms": float(1000 * seconds[pruned].mean()) if pruned.any() else None,
            "keepall_chunks": int((~pruned).sum()),
            "keepall_mean_latency_ms": float(1000 * seconds[~pruned].mean()) if (~pruned).any() else None,
            "token_histogram": {str(k): int(v) for k, v in sorted(Counter(tokens.tolist()).items())},
        },
        "wall_seconds": float(time.time() - started),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    parser.add_argument("--suites", nargs="+", default=["spatial", "object", "goal"])
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--checkpoint", default=COMBINED_CKPT)
    parser.add_argument("--checkpoint-mode", choices=("combined", "persuite"), default="combined")
    parser.add_argument("--output-label", default="50t")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cfg, vla, proc, ah, pp = load_oft(build_cfg(args.suites[0], checkpoint=args.checkpoint))
    agent_ckpt = torch.load(AGENT_MLP_PT, map_location="cuda")
    wrist_ckpt = torch.load(WRIST_MLP_PT, map_location="cuda")
    amlp = PruneMLP(agent_ckpt["in_dim"], agent_ckpt["hidden"]).to("cuda").eval()
    wmlp = PruneMLP(wrist_ckpt["in_dim"], wrist_ckpt["hidden"]).to("cuda").eval()
    amlp.load_state_dict(agent_ckpt["state_dict"])
    wmlp.load_state_dict(wrist_ckpt["state_dict"])
    wthr = float(wrist_ckpt["thr"])
    print(f"Loaded frozen MLPs; wrist threshold={wthr:.3f}; methods={args.methods}", flush=True)

    completed = []
    for method in args.methods:
        print(f"\n===== START {DISPLAY[method]} =====", flush=True)
        result = evaluate_method(method, args, cfg, vla, proc, ah, pp, amlp, wmlp, wthr)
        outfile = osp.join(args.outdir, f"{method}_{args.output_label}.json")
        atomic_json(outfile, result)
        completed.append(result)
        write_progress(args.progress, completed)
        print(f"===== SAVED {outfile} ({result['overall']}) =====", flush=True)


if __name__ == "__main__":
    main()
