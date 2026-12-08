"""
OURS wrist-pruning + EXACT ADP gate. Same as ours_waist_gate (agentview GT + wrist =
target+dest+halo, total budget 30% of 512, fallback to agent-30%-of-256 + wrist-FULL when
wrist has no target/dest) BUT the prune/keep decision uses ADP's real adjacent/extrema
controller (adp_gate.AdpGate), not the EMA stand-in. Videos only (no SR).

Output: fixed_results/ours_wrist_adp/video_OURSwristADP_<suite>_task<N>_<ok|fail>.mp4
Run: docker exec -e MUJOCO_GL=egl -e CUDA_VISIBLE_DEVICES=1 -e TF_CPP_MIN_LOG_LEVEL=3 \
       9a20cd5e3f04 python /workspace/openvla_oft/pruning/video_ours_wrist_adp.py
"""

# --- path bootstrap (auto-added during reorg): make pruning/ subfolders importable ---
import os as _os, sys as _sys
_PRUNE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # .../pruning
for _d in ("lib", "eval", "video", "mlp", "analysis", "viz", "bench"):
    _p = _os.path.join(_PRUNE, _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --- end path bootstrap ---

import os
import os.path as osp
import sys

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
import imageio  # noqa: E402
import cv2  # noqa: E402

from libero.libero import benchmark, get_libero_path  # noqa: E402
from experiments.robot.libero.libero_utils import (  # noqa: E402
    get_libero_env, get_libero_image, get_libero_wrist_image, get_libero_dummy_action, quat2axisangle,
)
from experiments.robot.openvla_utils import resize_image_for_policy, prepare_images_for_vla  # noqa: E402
from oft_infer import build_cfg, load_oft, SUITES, COMBINED_CKPT  # noqa: E402
from prune_forward import predict_chunk_pruned  # noqa: E402
from gt_oracle import parse_obj_of_interest, hand_route_score, HAND_BODIES  # noqa: E402
from adp_gate import AdpGate  # noqa: E402
# reuse the fixed coverage/resolve/overlay helpers
from video_ours_waist_gate import (cover, overlay, dilate_patches, topk_count, resolve_body_name,  # noqa: E402
                                   GRID, COL, HALO, HALO_COL, BUDGET, AGENT_FALLBACK_K)

SUITE2NAME = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
OUTDIR = osp.join(BASE, "pruning", "fixed_results", "ours_wrist_adp")
os.makedirs(OUTDIR, exist_ok=True)
WRIST_CAP = BUDGET // 2      # wrist may take at most half the 154 budget (fix: big goal fixtures
                             # used to eat the whole budget and starve the agentview)


def build_wrist_keep(tw2d, dw2d, halo2d, cap):
    """Prioritized wrist keep (target, then dest, then halo), capped at `cap` patches."""
    keep = np.zeros(256, bool)
    for grp in (tw2d, dw2d, halo2d):
        rem = cap - int(keep.sum())
        if rem <= 0:
            break
        idx = np.where(grp.reshape(-1) & ~keep)[0]
        keep[idx[:rem]] = True
    return keep


def patch_centroid(mask2d):
    ys, xs = np.where(mask2d)
    return None if len(xs) == 0 else (int(round(xs.mean())), int(round(ys.mean())))   # (col, row)


def route_patches(cover_sets):
    """Line (in the 16x16 patch grid) connecting the centroids of the given cover masks,
    e.g. hand -> target -> dest, so the agentview keep is connected."""
    m = np.zeros((GRID, GRID), np.uint8)
    pts = [c for c in (patch_centroid(s) for s in cover_sets) if c is not None]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(m, a, b, 1, 2)          # 2-patch-wide connecting band
    return m > 0


def run_task(cfg, vla, proc, ah, pp, suite, tid):
    cfg.suite = suite; cfg.dataset_subdir = SUITES[suite][1]; cfg.unnorm_key = SUITES[suite][1]
    bm = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
    task = bm.get_task(tid); instr = task.language
    ooi = parse_obj_of_interest(osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file))
    target_name = ooi[0] if ooi else None
    dest_name = ooi[-1] if len(ooi) > 1 else None
    env, _ = get_libero_env(task, "openvla", resolution=256); env.reset()
    obs = env.set_init_state(bm.get_task_init_states(tid)[0])
    route_bodies = [b for b in (resolve_body_name(env.sim, target_name), resolve_body_name(env.sim, dest_name)) if b]
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))

    ms = MAX_STEPS[suite]; frames, t, succ = [], 0, False
    gate = AdpGate(window=3, initial_state=0)
    while t < ms:
        step = {"image": resize_image_for_policy(get_libero_image(obs), 224),
                "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
                "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                         obs["robot0_gripper_qpos"])).astype(np.float32)}
        state = gate.state()
        gate.observe(obs["robot0_eef_pos"])                       # chunk-start eef

        tW = cover(cfg, env.sim, [target_name], "robot0_eye_in_hand")
        dW = cover(cfg, env.sim, [dest_name], "robot0_eye_in_hand")
        dW_halo = dilate_patches(dW, HALO)
        halo_only = dW_halo & ~dW & ~tW
        tP = cover(cfg, env.sim, [target_name], "agentview")
        dP = cover(cfg, env.sim, [dest_name], "agentview")
        hP = cover(cfg, env.sim, HAND_BODIES, "agentview")
        rt = route_patches([hP, tP, dP])                                   # hand->target->dest connecting band

        if state == 1:
            wrist_keep = build_wrist_keep(tW, dW, halo_only, WRIST_CAP)     # capped -> agent keeps >= BUDGET-CAP
            W = int(wrist_keep.sum())
            sp = hand_route_score(env.sim, route_bodies, cfg, camera="agentview", flipx=True)
            if W == 0:
                agent_budget = AGENT_FALLBACK_K; wrist_keep = np.ones(256, bool); fb = "-FALLBACK"
            else:
                agent_budget = max(1, BUDGET - W); fb = ""
            must = (tP | dP | hP | rt).reshape(-1)                         # objects + route (agentview)
            if int(must.sum()) >= agent_budget:                            # already exceeds budget
                agent_keep = topk_count(np.where(must, sp, -1e9), agent_budget)
            else:                                                          # force-keep objects+route, fill by score
                s2 = sp.astype(np.float64).copy(); s2[must] = 1e9
                agent_keep = topk_count(s2, agent_budget)
            km = np.concatenate([agent_keep, wrist_keep])
            glabel = f"PRUNE{fb} agent={int(agent_keep.sum())} wrist={W}"
        else:
            km = np.ones(512, bool); glabel = "KEEP-ALL"

        actions, _ = predict_chunk_pruned(cfg, vla, proc, ah, pp, step, instr, km)
        for a in actions:
            polP = np.asarray(prepare_images_for_vla([resize_image_for_policy(get_libero_image(obs), 224)], cfg)[0])
            polW = np.asarray(prepare_images_for_vla([resize_image_for_policy(get_libero_wrist_image(obs), 224)], cfg)[0])
            L = overlay(polP, km[:256], tP, dP, hP, "agentview", haloset=(rt & ~tP & ~dP & ~hP))
            R = overlay(polW, km[256:], tW, dW, np.zeros((GRID, GRID), bool), "wrist (target+dest+halo)", haloset=halo_only)
            canvas = np.concatenate([L, np.full((L.shape[0], 6, 3), 255, np.uint8), R], axis=1)
            bar = np.zeros((72, canvas.shape[1], 3), np.uint8)
            gcol = (0, 200, 255) if state == 1 else (160, 160, 160)
            cv2.putText(bar, f"[{suite} task{tid}] {instr[:60]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            cv2.putText(bar, f"OURS-wrist + ADP gate(adjacent/extrema)  {glabel}  ({int(km.sum())}/512 kept)",
                        (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, gcol, 1)
            cv2.putText(bar, "target", (6, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL["target"], 1)
            cv2.putText(bar, "dest", (78, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL["dest"], 1)
            cv2.putText(bar, "hand(agent)", (140, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL["hand"], 1)
            cv2.putText(bar, "dest-halo(wrist) / route(agent)", (255, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HALO_COL, 1)
            frames.append(np.concatenate([bar, canvas], axis=0))
            obs, _, done, _ = env.step(a.tolist()); t += 1
            gate.observe(obs["robot0_eef_pos"])                   # observe each executed step
            if done: succ = True; break
            if t >= ms: break
        gate.close_and_decide()                                   # decide next chunk's state
        if succ: break
    env.close()
    tag = "ok" if succ else "fail"
    out = osp.join(OUTDIR, f"video_OURSwristADP_{suite}_task{tid}_{tag}.mp4")
    imageio.mimsave(out, frames, fps=20)
    print(f"[{suite} task{tid}] success={succ} frames={len(frames)} :: {instr}", flush=True)
    return succ


def parse_pairs(tokens):
    return [(t.split(":")[0], int(t.split(":")[1])) for t in tokens]


def main():
    pairs = parse_pairs(sys.argv[1:]) if len(sys.argv) > 1 else \
        [(s, i) for s in ("spatial", "object", "goal") for i in range(10)]
    cfg, vla, proc, ah, pp = load_oft(build_cfg(pairs[0][0], checkpoint=COMBINED_CKPT))
    print(f"OURS wrist-prune + EXACT ADP gate  budget={BUDGET}/512  pairs={len(pairs)} -> {OUTDIR}", flush=True)
    rows = []
    for suite, tid in pairs:
        rows.append((suite, tid, run_task(cfg, vla, proc, ah, pp, suite, tid)))
    print("\n=== summary ===")
    for suite in ("spatial", "object", "goal"):
        sr = [r for r in rows if r[0] == suite]
        if sr:
            print(f"  {suite}: {sum(1 for r in sr if r[2])}/{len(sr)}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
