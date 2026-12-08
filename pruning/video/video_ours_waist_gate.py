"""
OURS "waist-gate" variant (v2), combined OFT checkpoint. Motion-gated pruning.

Whole-object GT coverage: each object's patches come from projecting ALL of its MuJoCo
GEOMS (size-scaled radii) — not a single center disk — so patches cover the full object.
Region/fixture destinations are resolved to real bodies/sites (e.g.
'wooden_cabinet_1_top_region' -> body 'wooden_cabinet_1_cabinet_top' = the top drawer, or
the region site), so the drawer gets covered/colored.

Per chunk, motion gate: coarse -> PRUNE, fine -> KEEP-ALL (512).
When PRUNE:
  wrist target/dest visible (W>0):  budget = 30% of 512 = 154.
      wrist keeps target + destination + halo around destination (W patches),
      agentview keeps top (154 - W) by hand_route_score. Total 154.
  wrist has NO target/dest (W==0):  agentview keeps 30% of 256 (~77),
      wrist kept FULL (256, unpruned). Total ~333.

Overlay: pruned=dark-grey; target=RED, dest=BLUE, hand=CYAN (agent only),
dest-halo=light-blue (wrist).

Tasks default: goal:3 spatial:1 spatial:8 (override via argv).
Output: fixed_results/ours_waist_gate/video_OURSwaist_<suite>_task<N>_<ok|fail>.mp4
"""

# --- path bootstrap (auto-added during reorg): make pruning/ subfolders importable ---
import os as _os, sys as _sys
_PRUNE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # .../pruning
for _d in ("lib", "eval", "video", "mlp", "analysis", "viz", "bench"):
    _p = _os.path.join(_PRUNE, _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --- end path bootstrap ---

import math
import os
import os.path as osp
import re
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
import robosuite.utils.camera_utils as CU  # noqa: E402

from libero.libero import benchmark, get_libero_path  # noqa: E402
from experiments.robot.libero.libero_utils import (  # noqa: E402
    get_libero_env, get_libero_image, get_libero_wrist_image, get_libero_dummy_action, quat2axisangle,
)
from experiments.robot.openvla_utils import resize_image_for_policy, prepare_images_for_vla  # noqa: E402
from oft_infer import build_cfg, load_oft, SUITES, COMBINED_CKPT  # noqa: E402
from prune_forward import predict_chunk_pruned  # noqa: E402
from gt_oracle import parse_obj_of_interest, hand_route_score, HAND_BODIES  # noqa: E402

GRID, PATCH, IMG, UP = 16, 14, 256, 2
NUM_WAIT = 10
RATIO = 0.30
BUDGET = int(round(RATIO * 512))                 # 154 (normal)
AGENT_FALLBACK_K = int(round(RATIO * 256))       # 77 (fallback: agent 30% of 256, wrist full)
HALO = 2
GREY = np.array([45, 45, 45], np.float32)
COL = {"target": (255, 40, 40), "dest": (40, 90, 255), "hand": (0, 220, 220)}
HALO_COL = (120, 200, 255)
REGION_MAP = [("_top_region", "_cabinet_top"), ("_middle_region", "_cabinet_middle"),
              ("_bottom_region", "_cabinet_bottom")]
SUITE2NAME = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
OUTDIR = osp.join(BASE, "pruning", "fixed_results", "ours_waist_gate")
os.makedirs(OUTDIR, exist_ok=True)


# ---------------- resolution: name -> geoms / site / body ----------------
def _has_body(sim, n):
    try:
        sim.model.body_name2id(n); return True
    except Exception:
        return False


def _has_site(sim, n):
    try:
        sim.model.site_name2id(n); return True
    except Exception:
        return False


def _body_geoms_rec(sim, bid):
    m = sim.model
    ids = {bid}
    for b in range(m.nbody):
        p = b
        while p != 0:
            p = m.body_parentid[p]
            if p == bid:
                ids.add(b); break
    geoms = []
    for b in ids:
        a, k = m.body_geomadr[b], m.body_geomnum[b]
        geoms += list(range(a, a + k))
    return geoms


def resolve_geom_spec(sim, name):
    """Return ('geoms', [ids]) covering the whole object, or ('site', sid), or None."""
    if name is None:
        return None
    m = sim.model
    for cand in (name, name + "_main"):
        if _has_body(sim, cand):
            gs = _body_geoms_rec(sim, m.body_name2id(cand))
            if gs:
                return ("geoms", gs)
    for suf, rep in REGION_MAP:
        if name.endswith(suf):
            cand = name[:-len(suf)] + rep
            if _has_body(sim, cand):
                gs = _body_geoms_rec(sim, m.body_name2id(cand))
                if gs:
                    return ("geoms", gs)
    if _has_site(sim, name):
        return ("site", m.site_name2id(name))
    mm = re.match(r"(.+?_\d+)", name)
    stem = mm.group(1) if mm else name
    gs = []
    for i in range(m.nbody):
        bn = m.body_id2name(i)
        if bn and bn.startswith(stem):
            gs += list(range(m.body_geomadr[i], m.body_geomadr[i] + m.body_geomnum[i]))
    return ("geoms", gs) if gs else None


def resolve_body_name(sim, name):
    """A single body name for hand_route_score routing, or None (site-only)."""
    if name is None:
        return None
    for cand in (name, name + "_main"):
        if _has_body(sim, cand):
            return cand
    for suf, rep in REGION_MAP:
        if name.endswith(suf):
            cand = name[:-len(suf)] + rep
            if _has_body(sim, cand):
                return cand
    # ORACLE_FIX_REGIONS=1: region goals with no matching body (stove cook region, cabinet top side,
    # rack top region, table regions) fall back to the region's own site so they join the route.
    if os.environ.get("ORACLE_FIX_REGIONS") == "1" and _has_site(sim, name):
        return name
    return None


def _proj(M, p):
    v = M @ np.array([p[0], p[1], p[2], 1.0])
    if v[2] <= 1e-3:
        return None
    c, r = v[0] / v[2], v[1] / v[2]
    if not (np.isfinite(c) and np.isfinite(r)):
        return None
    return (IMG - 1 - c, r)                       # flipx (both cameras)


def cover(cfg, sim, names, camera, site_r=22, min_r=5, max_r=70):
    """16x16 bool coverage of the WHOLE object(s) via their geoms (or region site)."""
    M = CU.get_camera_transform_matrix(sim, camera, IMG, IMG)
    canvas = np.zeros((IMG, IMG), np.uint8)
    for name in names:
        if name is None:
            continue
        spec = resolve_geom_spec(sim, name)
        if spec is None:
            continue
        if spec[0] == "site":
            c0 = _proj(M, sim.data.site_xpos[spec[1]])
            if c0 and -site_r <= c0[0] < IMG + site_r and -site_r <= c0[1] < IMG + site_r:
                cv2.circle(canvas, (int(round(c0[0])), int(round(c0[1]))), site_r, 1, -1)
            continue
        for g in spec[1]:
            C = np.asarray(sim.data.geom_xpos[g], float)
            rb = float(sim.model.geom_rbound[g])
            c0 = _proj(M, C)
            if c0 is None:
                continue
            rpx = 0.0
            for ax in ((rb, 0, 0), (0, rb, 0), (0, 0, rb)):
                c1 = _proj(M, C + np.array(ax))
                if c1 is not None:
                    rpx = max(rpx, math.hypot(c1[0] - c0[0], c1[1] - c0[1]))
            rpx = int(max(min_r, min(rpx, max_r)))
            if -rpx <= c0[0] < IMG + rpx and -rpx <= c0[1] < IMG + rpx:
                cv2.circle(canvas, (int(round(c0[0])), int(round(c0[1]))), rpx, 1, -1)
    pil = prepare_images_for_vla([np.stack([canvas * 255] * 3, -1).astype(np.uint8)], cfg)[0]
    cov = (np.asarray(pil)[:, :, 0] / 255.0).reshape(GRID, PATCH, GRID, PATCH).mean((1, 3))
    return cov > 0.05


def dilate_patches(mask2d, iters):
    if iters <= 0 or not mask2d.any():
        return mask2d
    return cv2.dilate(mask2d.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=iters) > 0


def topk_count(score, k):
    n = len(score)
    m = np.zeros(n, bool)
    if k <= 0:
        return m
    k = min(k, n)
    idx = np.argpartition(-score, k - 1)[:k]
    m[idx] = True
    return m


def overlay(img224, keep256, tset, dset, hset, camera, haloset=None):
    out = img224.astype(np.float32).copy()
    keep = np.asarray(keep256, bool).reshape(GRID, GRID)
    for r in range(GRID):
        for c in range(GRID):
            if not keep[r, c]:
                sl = (slice(r * PATCH, (r + 1) * PATCH), slice(c * PATCH, (c + 1) * PATCH))
                out[sl] = 0.40 * out[sl] + 0.60 * GREY
    out = cv2.resize(out.astype(np.uint8), (224 * UP, 224 * UP), interpolation=cv2.INTER_NEAREST)
    for k in range(GRID + 1):
        cv2.line(out, (k * PATCH * UP, 0), (k * PATCH * UP, 224 * UP), (60, 60, 60), 1)
        cv2.line(out, (0, k * PATCH * UP), (224 * UP, k * PATCH * UP), (60, 60, 60), 1)
    if haloset is not None:
        for r in range(GRID):
            for c in range(GRID):
                if haloset[r, c]:
                    cv2.rectangle(out, (c * PATCH * UP, r * PATCH * UP),
                                  ((c + 1) * PATCH * UP - 1, (r + 1) * PATCH * UP - 1), HALO_COL, 1)
    for r in range(GRID):
        for c in range(GRID):
            col = None
            if tset[r, c]:
                col = COL["target"]
            elif dset[r, c]:
                col = COL["dest"]
            elif hset[r, c]:
                col = COL["hand"]
            if col is not None:
                cv2.rectangle(out, (c * PATCH * UP, r * PATCH * UP),
                              ((c + 1) * PATCH * UP - 1, (r + 1) * PATCH * UP - 1), col, 2)
    cv2.putText(out, camera, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(out, f"kept {int(keep.sum())}/256", (6, 224 * UP - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1)
    return out


def run_task(cfg, vla, proc, ah, pp, suite, tid):
    cfg.suite = suite
    cfg.dataset_subdir = SUITES[suite][1]
    cfg.unnorm_key = SUITES[suite][1]
    bm = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
    task = bm.get_task(tid)
    instr = task.language
    ooi = parse_obj_of_interest(osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file))
    target_name = ooi[0] if ooi else None
    dest_name = ooi[-1] if len(ooi) > 1 else None

    env, _ = get_libero_env(task, "openvla", resolution=256)
    env.reset()
    obs = env.set_init_state(bm.get_task_init_states(tid)[0])
    route_bodies = [b for b in (resolve_body_name(env.sim, target_name), resolve_body_name(env.sim, dest_name)) if b]
    for _ in range(NUM_WAIT):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))

    ms = MAX_STEPS[suite]
    frames, t, succ = [], 0, False
    prev_eef, avg_d = None, None
    while t < ms:
        step = {
            "image": resize_image_for_policy(get_libero_image(obs), 224),
            "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
            "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                     obs["robot0_gripper_qpos"])).astype(np.float32),
        }
        cur = np.asarray(obs["robot0_eef_pos"], dtype=float)
        if prev_eef is None:
            state = 1
        else:
            d = float(np.linalg.norm(cur - prev_eef))
            avg_d = d if avg_d is None else 0.5 * avg_d + 0.5 * d
            state = 1 if d >= avg_d else 0
        prev_eef = cur

        # whole-object coverage (both cameras)
        tW = cover(cfg, env.sim, [target_name], "robot0_eye_in_hand")
        dW = cover(cfg, env.sim, [dest_name], "robot0_eye_in_hand")
        dW_halo = dilate_patches(dW, HALO)
        halo_only = dW_halo & ~dW & ~tW
        tP = cover(cfg, env.sim, [target_name], "agentview")
        dP = cover(cfg, env.sim, [dest_name], "agentview")
        hP = cover(cfg, env.sim, HAND_BODIES, "agentview")

        if state == 1:
            wrist_keep2d = tW | dW_halo
            if wrist_keep2d.sum() > BUDGET:
                wrist_keep2d = tW | dW                  # drop halo if over budget
            W = int(wrist_keep2d.sum())
            sp = hand_route_score(env.sim, route_bodies, cfg, camera="agentview", flipx=True)
            if W > 0:                                    # normal: 30% of 512, split
                agent_keep = topk_count(sp, max(0, BUDGET - W))
                wrist_keep = wrist_keep2d.reshape(-1)
                gate = f"PRUNE(30%/512) agent={int(agent_keep.sum())} wrist={W}"
            else:                                        # fallback: agent 30% of 256, wrist FULL
                agent_keep = topk_count(sp, AGENT_FALLBACK_K)
                wrist_keep = np.ones(256, bool)
                gate = f"PRUNE-FALLBACK agent={int(agent_keep.sum())}/256 wrist=FULL(256)"
            km = np.concatenate([agent_keep, wrist_keep])
        else:
            km = np.ones(512, bool)
            gate = "KEEP-ALL"

        actions, _ = predict_chunk_pruned(cfg, vla, proc, ah, pp, step, instr, km)
        for a in actions:
            polP = np.asarray(prepare_images_for_vla([resize_image_for_policy(get_libero_image(obs), 224)], cfg)[0])
            polW = np.asarray(prepare_images_for_vla([resize_image_for_policy(get_libero_wrist_image(obs), 224)], cfg)[0])
            L = overlay(polP, km[:256], tP, dP, hP, "agentview")
            R = overlay(polW, km[256:], tW, dW, np.zeros((GRID, GRID), bool), "wrist (target+dest+halo)", haloset=halo_only)
            canvas = np.concatenate([L, np.full((L.shape[0], 6, 3), 255, np.uint8), R], axis=1)
            bar = np.zeros((72, canvas.shape[1], 3), np.uint8)
            gcol = (0, 200, 255) if state == 1 else (160, 160, 160)
            cv2.putText(bar, f"[{suite} task{tid}] {instr[:60]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            cv2.putText(bar, f"OURS-waist+gate(v2)  {gate}  ({int(km.sum())}/512 kept)",
                        (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, gcol, 1)
            cv2.putText(bar, "target", (6, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL["target"], 1)
            cv2.putText(bar, "dest", (78, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL["dest"], 1)
            cv2.putText(bar, "hand(agent)", (140, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL["hand"], 1)
            cv2.putText(bar, "dest-halo(wrist)", (255, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, HALO_COL, 1)
            frames.append(np.concatenate([bar, canvas], axis=0))
            obs, _, done, _ = env.step(a.tolist())
            t += 1
            if done:
                succ = True
                break
            if t >= ms:
                break
        if succ:
            break
    env.close()

    tag = "ok" if succ else "fail"
    out = osp.join(OUTDIR, f"video_OURSwaist_{suite}_task{tid}_{tag}.mp4")
    imageio.mimsave(out, frames, fps=20)
    print(f"[{suite} task{tid}] success={succ} frames={len(frames)} target={target_name} dest={dest_name} "
          f"route={route_bodies} :: {instr}", flush=True)
    return succ


def parse_pairs(tokens):
    return [(t.split(":")[0], int(t.split(":")[1])) for t in tokens]


def main():
    pairs = parse_pairs(sys.argv[1:]) if len(sys.argv) > 1 else [("goal", 3), ("spatial", 1), ("spatial", 8)]
    cfg, vla, proc, ah, pp = load_oft(build_cfg(pairs[0][0], checkpoint=COMBINED_CKPT))
    print(f"Loaded combined checkpoint: {COMBINED_CKPT}")
    print(f"OURS-waist+gate(v2)  budget={BUDGET}/512  fallback agent={AGENT_FALLBACK_K}/256+wristFULL  pairs={pairs}", flush=True)
    for suite, tid in pairs:
        run_task(cfg, vla, proc, ah, pp, suite, tid)
    print("done", flush=True)


if __name__ == "__main__":
    main()
