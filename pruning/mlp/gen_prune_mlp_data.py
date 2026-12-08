"""
STAGE 1 — data generation for the learned pruner (oracle distillation).

Roll out the working 2-image OFT (combined ckpt, no prune) in the LIBERO sim. Per action
chunk, record:
  X = agentview projected patch embeddings [256, 4096]  (the exact tokens that get pruned;
      captured by wrapping vla._process_vision_features, which returns the 512 vision tokens
      = 256 agentview + 256 wrist; we keep the first 256 = agentview)
  y = hand_route_score(agentview) [256]  (GT importance teacher: hand + target + dest + route,
      distance-decayed; region destinations resolved to real bodies)

Saved resumably as one .npz per (suite, task, seed):
  prune_mlp_data/<suite>_t<tid>_s<seed>.npz  with X (fp16), y (fp16), suite/tid/seed/instr.

No dataset download needed — labels come from the sim oracle we already use.

Run inside container:
  docker exec -e MUJOCO_GL=egl -e CUDA_VISIBLE_DEVICES=0 -e TF_CPP_MIN_LOG_LEVEL=3 \
    9a20cd5e3f04 python /workspace/openvla_oft/pruning/gen_prune_mlp_data.py \
      --suites spatial object goal --tasks 10 --seeds 2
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

from libero.libero import benchmark, get_libero_path  # noqa: E402
from experiments.robot.libero.libero_utils import (  # noqa: E402
    get_libero_env, get_libero_image, get_libero_wrist_image, get_libero_dummy_action, quat2axisangle,
)
from experiments.robot.openvla_utils import resize_image_for_policy  # noqa: E402
from oft_infer import build_cfg, load_oft, SUITES, COMBINED_CKPT  # noqa: E402
from prune_forward import predict_chunk_pruned  # noqa: E402
from gt_oracle import parse_obj_of_interest, hand_route_score  # noqa: E402
from video_ours_waist_gate import resolve_body_name  # noqa: E402  (region -> real body)

SUITE2NAME = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
OUTDIR = osp.join(BASE, "pruning", "prune_mlp_data")
os.makedirs(OUTDIR, exist_ok=True)

# ---- capture the projected vision patch embeddings (512 vision tokens) ----
_CAP = {}


def install_capture(vla):
    orig = vla._process_vision_features

    def wrap(pixel_values, language_embeddings, use_film=False):
        out = orig(pixel_values, language_embeddings, use_film)
        _CAP["vis"] = out.detach().to(torch.float16).cpu()   # (1, 512, D)
        return out
    vla._process_vision_features = wrap


def run_episode(cfg, vla, proc, ah, pp, bm, suite, tid, seed):
    task = bm.get_task(tid)
    instr = task.language
    ooi = parse_obj_of_interest(osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file))
    env, _ = get_libero_env(task, "openvla", resolution=256)
    env.reset()
    inits = bm.get_task_init_states(tid)
    obs = env.set_init_state(inits[seed % len(inits)])
    route_bodies = [b for b in (resolve_body_name(env.sim, ooi[0] if ooi else None),
                                resolve_body_name(env.sim, ooi[-1] if len(ooi) > 1 else None)) if b]
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))

    ms = MAX_STEPS[suite]
    keep_all = np.ones(512, bool)
    Xs, ys = [], []
    t, succ = 0, False
    while t < ms:
        step = {"image": resize_image_for_policy(get_libero_image(obs), 224),
                "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
                "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                         obs["robot0_gripper_qpos"])).astype(np.float32)}
        actions, _ = predict_chunk_pruned(cfg, vla, proc, ah, pp, step, instr, keep_all)  # fills _CAP["vis"]
        vis = _CAP.get("vis")
        if vis is not None:
            Xs.append(vis[0, :256, :].numpy())                                  # agentview [256, D] fp16
            y = hand_route_score(env.sim, route_bodies, cfg, camera="agentview", flipx=True)
            ys.append(y.astype(np.float16))                                     # [256]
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
    env.close()
    return np.stack(Xs), np.stack(ys), succ, instr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["spatial", "object", "goal"], choices=list(SUITE2NAME))
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    cfg, vla, proc, ah, pp = load_oft(build_cfg(args.suites[0], checkpoint=COMBINED_CKPT))
    install_capture(vla)
    print(f"Loaded combined ckpt; capturing agentview patch embeddings -> {OUTDIR}", flush=True)

    total_chunks = 0
    for suite in args.suites:
        cfg.suite = suite
        cfg.dataset_subdir = SUITES[suite][1]
        cfg.unnorm_key = SUITES[suite][1]
        bm = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
        for tid in range(args.tasks):
            for seed in range(args.seeds):
                fn = osp.join(OUTDIR, f"{suite}_t{tid}_s{seed}.npz")
                if osp.exists(fn):
                    d = np.load(fn); total_chunks += d["X"].shape[0]
                    print(f"  skip {osp.basename(fn)} (exists, {d['X'].shape[0]} chunks)", flush=True)
                    continue
                X, y, succ, instr = run_episode(cfg, vla, proc, ah, pp, bm, suite, tid, seed)
                np.savez_compressed(fn, X=X, y=y, suite=suite, tid=tid, seed=seed, success=succ, instr=instr)
                total_chunks += X.shape[0]
                print(f"  {osp.basename(fn)}: {X.shape[0]} chunks X{X.shape} y{y.shape} succ={succ} "
                      f"(total {total_chunks})", flush=True)

    print(f"\nDONE. total chunks={total_chunks}  (~{total_chunks * 256} patch samples)")
    print(f"dataset dir: {OUTDIR}")


if __name__ == "__main__":
    main()
