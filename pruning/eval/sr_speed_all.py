"""
Unified SR + SPEED benchmark for all 4 methods, combined OpenVLA-OFT checkpoint,
3 suites (spatial/object/goal) x 10 tasks x N trials. Single harness => apples-to-apples.

Methods:
  none        : keep all 512 vision tokens (plain OFT, no pruning).
  adp         : DYNAMIC ADP (correct, NOT the failed static one) = motion gate; coarse
                motion -> ADP cross-modal attention keep-mask (qk_layer0, split 0.4/0.6,
                keep=ratio); fine motion -> keep all.
  ours_nogate : every chunk -> agentview sim-GT (hand+target+dest+route) top-ratio; wrist FULL.
  ours_gate   : motion gate; coarse -> agentview sim-GT top-ratio + wrist FULL; fine -> keep all.

Speed: per chunk we time (cuda-synced) the mask computation (t_mask) and the pruned policy
forward (t_fwd = predict_chunk_pruned), and record kept vision tokens. Reported per method:
mean t_fwd (ms/chunk), mean tokens kept /512, and forward speedup vs none.

Incremental JSON is written after every task so partial results survive a crash.

Run inside container:
  docker exec -e MUJOCO_GL=egl -e CUDA_VISIBLE_DEVICES=0 -e TF_CPP_MIN_LOG_LEVEL=3 \
    9a20cd5e3f04 python /workspace/openvla_oft/pruning/sr_speed_all.py --trials 5
"""

# --- path bootstrap (auto-added during reorg): make pruning/ subfolders importable ---
import os as _os, sys as _sys
_PRUNE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # .../pruning
for _d in ("lib", "eval", "video", "mlp", "analysis", "viz", "bench"):
    _p = _os.path.join(_PRUNE, _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --- end path bootstrap ---

import argparse
import json
import os
import os.path as osp
import sys
import time

os.environ["MUJOCO_GL"] = "egl"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# Diffusion is disabled for these L1-head evaluations.  The current container's
# newer diffusers package otherwise rejects the frozen OFT peft version at import.
os.environ["_CHECK_PEFT"] = "0"
BASE = os.environ.get("OFT_BASE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(BASE, "repo"), os.path.join(BASE, "LIBERO"), os.path.join(BASE, "pruning")]

import torch  # noqa: E402
_ol = torch.load
torch.load = lambda *a, **k: (k.setdefault("weights_only", False), _ol(*a, **k))[1]

import tensorflow as tf  # noqa: E402
tf.config.set_visible_devices([], "GPU")

import numpy as np  # noqa: E402

from libero.libero import benchmark, get_libero_path  # noqa: E402
from experiments.robot.libero.libero_utils import (  # noqa: E402
    get_libero_env, get_libero_image, get_libero_wrist_image, get_libero_dummy_action, quat2axisangle,
)
from experiments.robot.openvla_utils import resize_image_for_policy  # noqa: E402

from oft_infer import build_cfg, load_oft, SUITES, COMBINED_CKPT  # noqa: E402
from prune_forward import predict_chunk_pruned, build_inputs  # noqa: E402
from gt_oracle import parse_obj_of_interest, obj_body_names, hand_route_score  # noqa: E402
from adp_prune import adp_keep_mask  # noqa: E402

SUITE2NAME = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
METHODS = ["none", "adp", "ours_nogate", "ours_gate"]


def topk(score, ratio):
    n = len(score)
    k = max(1, int(round(n * ratio)))
    idx = np.argpartition(-score, k - 1)[:k]
    m = np.zeros(n, bool)
    m[idx] = True
    return m


def build_step(obs):
    return {
        "image": resize_image_for_policy(get_libero_image(obs), 224),
        "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
        "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                 obs["robot0_gripper_qpos"])).astype(np.float32),
    }


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def compute_mask(method, env, step, instr, body_names, state, ratio, cfg, vla, proc):
    """Return (keep_mask[512], t_mask_seconds)."""
    _sync(); t0 = time.perf_counter()
    if method == "none":
        km = np.ones(512, bool)
    elif method == "adp":
        if state == 0:
            km = np.ones(512, bool)
        else:
            inputs, _ = build_inputs(cfg, vla, proc, step, instr)
            km = adp_keep_mask(vla, inputs, ratio)
    elif method == "ours_nogate":
        sp = hand_route_score(env.sim, body_names, cfg, camera="agentview", flipx=True)
        km = np.concatenate([topk(sp, ratio), np.ones(256, bool)])
    elif method == "ours_gate":
        if state == 0:
            km = np.ones(512, bool)
        else:
            sp = hand_route_score(env.sim, body_names, cfg, camera="agentview", flipx=True)
            km = np.concatenate([topk(sp, ratio), np.ones(256, bool)])
    else:
        raise ValueError(method)
    _sync(); return km, time.perf_counter() - t0


def run_ep(env, method, init_state, body_names, instr, ms, ratio, cfg, vla, proc, ah, pp, tmeter):
    """One rollout; appends (t_fwd, nkept) per chunk to tmeter; returns success."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
    t, succ, prev_eef, avg_d = 0, False, None, None
    while t < ms:
        step = build_step(obs)
        cur = np.asarray(obs["robot0_eef_pos"], dtype=float)
        if prev_eef is None:
            state = 1
        else:
            d = float(np.linalg.norm(cur - prev_eef))
            avg_d = d if avg_d is None else 0.5 * avg_d + 0.5 * d
            state = 1 if d >= avg_d else 0
        prev_eef = cur

        km, t_mask = compute_mask(method, env, step, instr, body_names, state, ratio, cfg, vla, proc)
        _sync(); t0 = time.perf_counter()
        actions, nkept = predict_chunk_pruned(cfg, vla, proc, ah, pp, step, instr, km)
        _sync(); t_fwd = time.perf_counter() - t0
        tmeter["t_fwd"].append(t_fwd)
        tmeter["t_mask"].append(t_mask)
        tmeter["nkept"].append(int(nkept))

        for a in actions:
            obs, _, done, _ = env.step(a.tolist())
            t += 1
            if done:
                succ = True
                break
            if t >= ms:
                break
        if succ:
            break
    return succ


def summarize(results, trials):
    out = {"trials": trials, "ratio": results["ratio"], "methods": {}}
    for m in results["methods"]:
        R = results["methods"][m]
        per_suite = {}
        tot_s = tot_t = 0
        for suite, (s, t) in R["sr"].items():
            per_suite[suite] = {"succ": s, "total": t, "sr": (100.0 * s / t if t else 0.0)}
            tot_s += s; tot_t += t
        tf = R["t_fwd"]; nk = R["nkept"]
        out["methods"][m] = {
            "sr_overall": (100.0 * tot_s / tot_t if tot_t else 0.0),
            "succ": tot_s, "total": tot_t,
            "per_suite": per_suite,
            "mean_t_fwd_ms": (1000.0 * sum(tf) / len(tf)) if tf else None,
            "mean_t_mask_ms": (1000.0 * sum(R["t_mask"]) / len(R["t_mask"])) if R["t_mask"] else None,
            "mean_tokens_kept": (sum(nk) / len(nk)) if nk else None,
            "n_chunks": len(tf),
            "per_task_init_outcomes": R.get("outcomes", {}),
        }
    base = out["methods"]["none"]["mean_t_fwd_ms"] if "none" in out["methods"] else None
    for m in results["methods"]:
        mt = out["methods"][m]["mean_t_fwd_ms"]
        out["methods"][m]["fwd_speedup_vs_none"] = (base / mt) if (base and mt) else None
    return out


def main():
    global METHODS
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["spatial", "object", "goal"], choices=list(SUITE2NAME))
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.30)
    ap.add_argument("--outfile", default=os.path.join(BASE, "pruning", "fixed_results", "sr_speed_all.json"))
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS, help="subset of methods to run")
    ap.add_argument("--checkpoint-mode", choices=["combined", "persuite"], default="combined",
                    help="Use the all-suite checkpoint or one suite's specialist checkpoint")
    args = ap.parse_args()
    os.makedirs(osp.dirname(args.outfile), exist_ok=True)

    if args.checkpoint_mode == "persuite" and len(args.suites) != 1:
        ap.error("--checkpoint-mode persuite requires exactly one suite")
    checkpoint_id = COMBINED_CKPT if args.checkpoint_mode == "combined" else SUITES[args.suites[0]][0]
    checkpoint = checkpoint_id
    if not osp.isdir(checkpoint):
        from huggingface_hub import snapshot_download
        checkpoint = snapshot_download(repo_id=checkpoint_id, local_files_only=True)
    cfg, vla, proc, ah, pp = load_oft(build_cfg(args.suites[0], checkpoint=checkpoint))
    print(f"Loaded {args.checkpoint_mode} checkpoint: {checkpoint_id} ({checkpoint})")
    METHODS = list(args.methods)
    print(f"SR+SPEED  methods={METHODS}  suites={args.suites}  tasks={args.tasks}  trials={args.trials}  ratio={args.ratio}", flush=True)

    results = {"ratio": args.ratio, "methods": {m: {"sr": {}, "t_fwd": [], "t_mask": [], "nkept": [], "outcomes": {}} for m in METHODS}}

    for suite in args.suites:
        cfg.suite = suite
        cfg.dataset_subdir = SUITES[suite][1]
        cfg.unnorm_key = SUITES[suite][1]
        assert cfg.unnorm_key in vla.norm_stats
        bm = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
        ms = MAX_STEPS[suite]
        last = min(args.first + args.tasks, bm.n_tasks)
        for m in METHODS:
            results["methods"][m]["sr"].setdefault(suite, [0, 0])
        print(f"\n=== suite={suite}  tasks {args.first}..{last - 1} ===", flush=True)

        for tid in range(args.first, last):
            task = bm.get_task(tid)
            instr = task.language
            body_names = obj_body_names(parse_obj_of_interest(
                osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)))
            inits = bm.get_task_init_states(tid)
            env, _ = get_libero_env(task, "openvla", resolution=256)
            for m in METHODS:
                oc = results["methods"][m]["outcomes"].setdefault(suite, {}).setdefault(str(tid), [])
                for tr in range(args.trials):
                    init = inits[tr % len(inits)]
                    tmeter = results["methods"][m]
                    ok = run_ep(env, m, init, body_names, instr, ms, args.ratio, cfg, vla, proc, ah, pp, tmeter)
                    oc.append(bool(ok))
                    results["methods"][m]["sr"][suite][0] += int(ok)
                    results["methods"][m]["sr"][suite][1] += 1
                sc, tt = results["methods"][m]["sr"][suite]
                print(f"  [{suite} task{tid}] {m:12s}: {sc}/{tt}", flush=True)
            env.close()
            # incremental save
            partial = summarize(results, args.trials)
            partial["config"] = {"checkpoint_mode": args.checkpoint_mode, "checkpoint": checkpoint_id,
                                 "resolved_checkpoint": checkpoint,
                                 "suites": args.suites, "tasks": args.tasks, "trials": args.trials}
            with open(args.outfile, "w") as f:
                json.dump(partial, f, indent=2)

    final = summarize(results, args.trials)
    final["config"] = {"checkpoint_mode": args.checkpoint_mode, "checkpoint": checkpoint_id,
                       "resolved_checkpoint": checkpoint,
                       "suites": args.suites, "tasks": args.tasks, "trials": args.trials}
    with open(args.outfile, "w") as f:
        json.dump(final, f, indent=2)

    print("\n================ SR + SPEED SUMMARY (combined OFT, {} trials/task) ================".format(args.trials))
    print(f"{'method':12s} | {'SR%':>6} | {'spatial':>8} {'object':>8} {'goal':>8} | {'t_fwd ms':>9} | {'tok/512':>8} | {'speedup':>7}")
    for m in METHODS:
        M = final["methods"][m]
        ps = M["per_suite"]
        def g(s): return f"{ps[s]['succ']}/{ps[s]['total']}" if s in ps else "-"
        sp = M["fwd_speedup_vs_none"]
        print(f"{m:12s} | {M['sr_overall']:5.1f}% | {g('spatial'):>8} {g('object'):>8} {g('goal'):>8} | "
              f"{(M['mean_t_fwd_ms'] or 0):9.1f} | {(M['mean_tokens_kept'] or 0):8.1f} | {(sp or 0):6.2f}x")
    print(f"\nSaved: {args.outfile}")


if __name__ == "__main__":
    main()
