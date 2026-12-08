"""
SR + SPEED for the GREEN v2 / v3 wrist-pruning variants (exact ADP gate, GT scorer),
5 trials (= LIBERO canonical init states #0-#4). Keep-mask logic is ported 1:1 from
fixed_results/ours_wrist_adp/green/video_ours_wrist_adp_green_v2.py / _v3.py:

  v2 : total 205/512 (40%), wrist cap 102, wrist keep = target > dest > target-halo >
       dest-halo; agentview = must(objects+hand+route) + fill by route score;
       W==0 fallback -> agent 102 + wrist full.
  v3 : total 154/512 (30%) at ADP's fixed split agent 62 / wrist 92; wrist ring-fills
       to exactly 92 (image-center seed if no object visible); no fallback.
  v3_40 : v3 strategy at 40% total (205/512), same 0.4/0.6 split -> agent 82 / wrist 123.

Speed = cuda-synced per-chunk policy-forward latency + tokens kept, split into
pruned chunks vs keep-all (512) chunks so the same run yields the speedup baseline.
Saves per-(suite,task,init) outcomes (lesson learned: the original wrist run kept
only suite totals).

Run: docker exec -e MUJOCO_GL=egl -e CUDA_VISIBLE_DEVICES=1 -e TF_CPP_MIN_LOG_LEVEL=3 \
       9a20cd5e3f04 python /workspace/openvla_oft/pruning/sr_speed_wrist_v23.py --variant v2
Output: fixed_results/sr_speed_wrist_<variant>.json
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
from prune_forward import predict_chunk_pruned  # noqa: E402
from gt_oracle import parse_obj_of_interest, hand_route_score, HAND_BODIES  # noqa: E402
from video_ours_waist_gate import (cover, dilate_patches, topk_count, resolve_body_name,  # noqa: E402
                                   GRID, HALO)
from video_ours_wrist_adp import route_patches  # noqa: E402
from adp_gate import AdpGate  # noqa: E402

SUITE2NAME = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}

# v2 budget (40%)
B2 = int(round(0.40 * 512)); CAP2 = B2 // 2; FB2 = int(round(0.40 * 256))      # 205 / 102 / 102
# v3 budget (ADP's exact numbers: 30%, split 0.4/0.6)
B3 = int(round(0.30 * 512)); A3 = int(round(B3 * 0.4)); W3 = B3 - A3           # 154 / 62 / 92
# v3_40 budget: v3 strategy at 40% total, same 0.4/0.6 split
B3_40 = int(round(0.40 * 512)); A3_40 = int(round(B3_40 * 0.4)); W3_40 = B3_40 - A3_40   # 205 / 82 / 123


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_wrist_keep_prio(tw2d, dw2d, thalo2d, dhalo2d, cap):
    """Prioritized wrist keep: target > dest > target-halo > dest-halo, capped at `cap`."""
    keep = np.zeros(256, bool)
    for grp in (tw2d, dw2d, thalo2d, dhalo2d):
        rem = cap - int(keep.sum())
        if rem <= 0:
            break
        idx = np.where(grp.reshape(-1) & ~keep)[0]
        keep[idx[:rem]] = True
    return keep


def fill_to_budget(keep2d, budget):
    """Grow the kept set by dilation rings (row-major within a ring) to exactly `budget`."""
    keep2d = keep2d.copy()
    if not keep2d.any():                                  # nothing visible: seed 2x2 image center
        c = GRID // 2
        keep2d[c - 1:c + 1, c - 1:c + 1] = True
    while int(keep2d.sum()) < budget:
        ring = dilate_patches(keep2d, 1) & ~keep2d
        if not ring.any():
            break
        need = budget - int(keep2d.sum())
        flat = keep2d.reshape(-1)
        flat[np.where(ring.reshape(-1))[0][:need]] = True
    return keep2d


def _agent_keep(env, cfg, tn, dn, rb, budget):
    tP = cover(cfg, env.sim, [tn], "agentview")
    dP = cover(cfg, env.sim, [dn], "agentview")
    hP = cover(cfg, env.sim, HAND_BODIES, "agentview")
    rt = route_patches([hP, tP, dP])
    sp = hand_route_score(env.sim, rb, cfg, camera="agentview", flipx=True)
    must = (tP | dP | hP | rt).reshape(-1)
    if int(must.sum()) >= budget:
        return topk_count(np.where(must, sp, -1e9), budget)
    s2 = sp.astype(np.float64).copy(); s2[must] = 1e9
    return topk_count(s2, budget)


def _wrist_groups(env, cfg, tn, dn):
    tW = cover(cfg, env.sim, [tn], "robot0_eye_in_hand")
    dW = cover(cfg, env.sim, [dn], "robot0_eye_in_hand")
    t_halo = dilate_patches(tW, HALO) & ~tW & ~dW
    d_halo = dilate_patches(dW, HALO) & ~dW & ~tW
    return tW, dW, t_halo, d_halo


def v2_mask(env, cfg, tn, dn, rb, state):
    if state == 0:
        return np.ones(512, bool)
    tW, dW, t_halo, d_halo = _wrist_groups(env, cfg, tn, dn)
    wrist = build_wrist_keep_prio(tW, dW, t_halo, d_halo, CAP2)
    W = int(wrist.sum())
    if W == 0:
        return np.concatenate([_agent_keep(env, cfg, tn, dn, rb, FB2), np.ones(256, bool)])
    return np.concatenate([_agent_keep(env, cfg, tn, dn, rb, max(1, B2 - W)), wrist])


def _v3_mask_budget(env, cfg, tn, dn, rb, state, a_budget, w_budget):
    if state == 0:
        return np.ones(512, bool)
    tW, dW, t_halo, d_halo = _wrist_groups(env, cfg, tn, dn)
    wk = build_wrist_keep_prio(tW, dW, t_halo, d_halo, w_budget).reshape(GRID, GRID)
    wrist = fill_to_budget(wk, w_budget).reshape(-1)
    return np.concatenate([_agent_keep(env, cfg, tn, dn, rb, a_budget), wrist])


def v3_mask(env, cfg, tn, dn, rb, state):
    return _v3_mask_budget(env, cfg, tn, dn, rb, state, A3, W3)


def v3_40_mask(env, cfg, tn, dn, rb, state):
    """v3 strategy (fixed 0.4/0.6 split, wrist ring-filled) at a 40% total budget: agent 82 / wrist 123."""
    return _v3_mask_budget(env, cfg, tn, dn, rb, state, A3_40, W3_40)


MASKS = {"v2": v2_mask, "v3": v3_mask, "v3_40": v3_40_mask}


def run_ep(env, cfg, vla, proc, ah, pp, mask_fn, tn, dn, rb, init, instr, ms, tmeter):
    env.reset(); obs = env.set_init_state(init)
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
    gate = AdpGate(window=3, initial_state=0)
    t, succ = 0, False
    while t < ms:
        step = {"image": resize_image_for_policy(get_libero_image(obs), 224),
                "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
                "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                         obs["robot0_gripper_qpos"])).astype(np.float32)}
        state = gate.state(); gate.observe(obs["robot0_eef_pos"])
        km = mask_fn(env, cfg, tn, dn, rb, state)
        _sync(); t0 = time.perf_counter()
        actions, _ = predict_chunk_pruned(cfg, vla, proc, ah, pp, step, instr, km)
        _sync(); dt = time.perf_counter() - t0
        tmeter["dt"].append(dt); tmeter["nk"].append(int(km.sum()))
        for a in actions:
            obs, _, done, _ = env.step(a.tolist()); t += 1
            gate.observe(obs["robot0_eef_pos"])
            if done: succ = True; break
            if t >= ms: break
        gate.close_and_decide()
        if succ: break
    return succ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["v2", "v3", "v3_40"])
    ap.add_argument("--suites", nargs="+", default=["spatial", "object", "goal"])
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--task-ids", type=int, nargs="+", default=None, help="run only these task ids")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--checkpoint-mode", choices=["combined", "persuite"], default="combined",
                    help="Use the all-suite checkpoint or the specialist checkpoint for the selected suite")
    ap.add_argument("--outfile", default=None, help="default: fixed_results/sr_speed_wrist_<variant>.json")
    args = ap.parse_args()
    mask_fn = MASKS[args.variant]

    if args.checkpoint_mode == "persuite" and len(args.suites) != 1:
        ap.error("--checkpoint-mode persuite requires exactly one suite; run one process per specialist checkpoint")
    checkpoint_id = COMBINED_CKPT if args.checkpoint_mode == "combined" else SUITES[args.suites[0]][0]
    checkpoint = checkpoint_id
    if args.checkpoint_mode == "persuite" and not osp.isdir(checkpoint):
        from huggingface_hub import snapshot_download
        checkpoint = snapshot_download(repo_id=checkpoint_id, local_files_only=True)
    cfg, vla, proc, ah, pp = load_oft(build_cfg(args.suites[0], checkpoint=checkpoint))
    print(f"GREEN {args.variant} SR+SPEED  trials={args.trials}  "
          f"checkpoint_mode={args.checkpoint_mode}  checkpoint={checkpoint_id}", flush=True)

    res, detail, tm = {}, {}, {"dt": [], "nk": []}
    for suite in args.suites:
        cfg.suite = suite; cfg.dataset_subdir = SUITES[suite][1]; cfg.unnorm_key = SUITES[suite][1]
        bm = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
        ms = MAX_STEPS[suite]; ok = tot = 0; detail[suite] = {}
        for tid in (args.task_ids if args.task_ids is not None else range(args.tasks)):
            task = bm.get_task(tid); instr = task.language; inits = bm.get_task_init_states(tid)
            ooi = parse_obj_of_interest(osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file))
            tn = ooi[0] if ooi else None; dn = ooi[-1] if len(ooi) > 1 else None
            env, _ = get_libero_env(task, "openvla", resolution=256)
            rb = [b for b in (resolve_body_name(env.sim, tn), resolve_body_name(env.sim, dn)) if b]
            outcomes = []
            for tr in range(args.trials):
                s = run_ep(env, cfg, vla, proc, ah, pp, mask_fn, tn, dn, rb,
                           inits[tr % len(inits)], instr, ms, tm)
                outcomes.append(bool(s)); ok += int(s); tot += 1
            env.close()
            detail[suite][str(tid)] = outcomes
            print(f"  [{args.variant}/{suite} task{tid}] {sum(outcomes)}/{len(outcomes)}  "
                  f"inits={''.join('T' if o else 'F' for o in outcomes)}  ({ok}/{tot})", flush=True)
        res[suite] = [ok, tot]

    dt = np.asarray(tm["dt"]); nk = np.asarray(tm["nk"])
    pruned = nk < 512
    out = {"config": {"checkpoint_mode": args.checkpoint_mode, "checkpoint": checkpoint_id,
                      "suites": args.suites, "tasks": args.tasks, "task_ids": args.task_ids, "trials": args.trials,
                      "oracle_fix_regions": os.environ.get("ORACLE_FIX_REGIONS") == "1"},
           args.variant: {
        "sr": res,
        "per_task_init_outcomes": detail,          # detail[suite][tid] = [init0..init4 bools]
        "mean_t_fwd_ms": 1000 * float(dt.mean()),
        "mean_tokens_kept": float(nk.mean()),
        "pruned_chunks": {"n": int(pruned.sum()), "mean_t_fwd_ms": 1000 * float(dt[pruned].mean()) if pruned.any() else None,
                          "mean_tokens": float(nk[pruned].mean()) if pruned.any() else None},
        "keepall_chunks": {"n": int((~pruned).sum()), "mean_t_fwd_ms": 1000 * float(dt[~pruned].mean()) if (~pruned).any() else None},
    }}
    to = sum(v[0] for v in res.values()); tt = sum(v[1] for v in res.values())
    print(f"\n[{args.variant}]  SR {to}/{tt} ({100.0*to/tt:.1f}%)   fwd={out[args.variant]['mean_t_fwd_ms']:.1f}ms   "
          f"tok={out[args.variant]['mean_tokens_kept']:.0f}/512", flush=True)
    for suite in args.suites:
        o, t = res[suite]; print(f"    {suite:8s}: {o}/{t} ({100.0*o/t:.1f}%)")
    path = args.outfile or osp.join(BASE, "pruning", "fixed_results", f"sr_speed_wrist_{args.variant}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"saved {path}\ndone", flush=True)


if __name__ == "__main__":
    main()
