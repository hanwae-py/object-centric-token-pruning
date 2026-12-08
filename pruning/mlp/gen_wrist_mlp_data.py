"""
Data generation for the WRIST importance MLP (deployable wrist pruning).

Roll out 2-image OFT (no prune) in the sim; per action chunk save:
  X = WRIST projected patch embeddings [256, 4096]  (second half of the 512 vision tokens)
  y = wrist target+dest MASK [256] (binary): 1 if the patch is covered by the target OR
      destination object in the wrist view (whole-object `cover`, region-resolved). This is
      the teacher for "which wrist patches are the manipulated objects" (the halo is a
      deterministic dilation applied at inference, so it is NOT part of the label).

Saved resumably per (suite, task, seed): wrist_mlp_data/<suite>_t<tid>_s<seed>.npz
Run: python gen_wrist_mlp_data.py --suites spatial object goal --tasks 10 --seeds 2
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
from gt_oracle import parse_obj_of_interest  # noqa: E402
from video_ours_waist_gate import cover  # noqa: E402  (whole-object coverage + region resolve)

SUITE2NAME = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "long": "libero_10"}
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300, "long": 520}
OUTDIR = osp.join(BASE, "pruning", "wrist_mlp_data")
os.makedirs(OUTDIR, exist_ok=True)
_CAP = {}


def install_capture(vla):
    orig = vla._process_vision_features

    def wrap(pixel_values, language_embeddings, use_film=False):
        out = orig(pixel_values, language_embeddings, use_film)
        _CAP["vis"] = out.detach().to(torch.float16).cpu()
        return out
    vla._process_vision_features = wrap


def run_episode(cfg, vla, proc, ah, pp, bm, suite, tid, seed):
    task = bm.get_task(tid)
    instr = task.language
    ooi = parse_obj_of_interest(osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file))
    tname = ooi[0] if ooi else None
    dname = ooi[-1] if len(ooi) > 1 else None
    env, _ = get_libero_env(task, "openvla", resolution=256)
    env.reset()
    inits = bm.get_task_init_states(tid)
    obs = env.set_init_state(inits[seed % len(inits)])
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
        actions, _ = predict_chunk_pruned(cfg, vla, proc, ah, pp, step, instr, keep_all)
        vis = _CAP.get("vis")
        if vis is not None:
            Xs.append(vis[0, 256:512, :].numpy())                          # WRIST [256, D]
            tw = cover(cfg, env.sim, [tname], "robot0_eye_in_hand")
            dw = cover(cfg, env.sim, [dname], "robot0_eye_in_hand")
            ys.append((tw | dw).reshape(-1).astype(np.float16))            # binary [256]
        for a in actions:
            obs, _, done, _ = env.step(a.tolist()); t += 1
            if done: succ = True; break
            if t >= ms: break
        if succ: break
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
    print(f"WRIST data gen (X=wrist emb, y=target+dest mask) -> {OUTDIR}", flush=True)
    total = 0
    for suite in args.suites:
        cfg.suite = suite; cfg.dataset_subdir = SUITES[suite][1]; cfg.unnorm_key = SUITES[suite][1]
        bm = benchmark.get_benchmark_dict()[SUITE2NAME[suite]]()
        for tid in range(args.tasks):
            for seed in range(args.seeds):
                fn = osp.join(OUTDIR, f"{suite}_t{tid}_s{seed}.npz")
                if osp.exists(fn):
                    total += int(np.load(fn)["X"].shape[0]); print(f"  skip {osp.basename(fn)}", flush=True); continue
                X, y, succ, instr = run_episode(cfg, vla, proc, ah, pp, bm, suite, tid, seed)
                np.savez_compressed(fn, X=X, y=y, suite=suite, tid=tid, seed=seed, success=succ)
                total += X.shape[0]
                print(f"  {osp.basename(fn)}: {X.shape[0]} chunks  pos_rate={float(y.mean()):.3f}  (total {total})", flush=True)
    print(f"\nDONE. total chunks={total}\ndir: {OUTDIR}")


if __name__ == "__main__":
    main()
