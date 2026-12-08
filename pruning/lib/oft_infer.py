"""
Foundation: load OpenVLA-OFT (L1-regression, LIBERO-spatial) and run a VALID
action prediction on offline LIBERO dataset frames (no simulator).

This is the substrate for the segmentation-oracle token-pruning experiment.
Run directly to validate the milestone: predicted action chunk ~= ground truth.

Inside container:  CUDA_VISIBLE_DEVICES=0 python /workspace/openvla_oft/pruning/oft_infer.py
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
import sys
from types import SimpleNamespace

# --- make the cloned openvla-oft repo importable (its `prismatic`, not the stub) ---
# Portable base: OFT_BASE env override, else the parent of this pruning/ dir. Inside
# the original container this resolves to /workspace/openvla_oft (unchanged); on any
# other machine it resolves to wherever the openvla_oft/ folder was copied.
BASE = os.environ.get("OFT_BASE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.join(BASE, "repo")
sys.path.insert(0, REPO)

# Keep TensorFlow on CPU: the repo's image preprocessing uses tf ops that JIT on
# GPU and fail (missing libdevice). torch keeps the GPU; tf resize is trivial on CPU.
import tensorflow as tf  # noqa: E402
tf.config.set_visible_devices([], "GPU")

import numpy as np
import torch
from PIL import Image

DATASET_REPO = "openvla/modified_libero_rlds"

# suite -> (checkpoint id, dataset subdir == unnorm_key)
SUITES = {
    "spatial": ("moojink/openvla-7b-oft-finetuned-libero-spatial", "libero_spatial_no_noops"),
    "object":  ("moojink/openvla-7b-oft-finetuned-libero-object",  "libero_object_no_noops"),
    "goal":    ("moojink/openvla-7b-oft-finetuned-libero-goal",    "libero_goal_no_noops"),
    "long":    ("moojink/openvla-7b-oft-finetuned-libero-10",      "libero_10_no_noops"),
}

# Single policy trained on all four LIBERO suites combined. Its dataset_statistics
# ships every suite's unnorm_key, so ONE loaded checkpoint evaluates every suite:
# keep the per-suite unnorm_key (from SUITES) and just point pretrained_checkpoint here.
COMBINED_CKPT = "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"


def build_cfg(suite="spatial", checkpoint=None):
    """Minimal cfg expected by the repo's get_* loaders (hub-checkpoint path).

    checkpoint: override the per-suite checkpoint. Pass COMBINED_CKPT to use the
    single all-suites policy while keeping `suite`'s unnorm_key so actions/proprio
    are (un)normalized with that suite's stats.
    """
    model_id, unnorm_key = SUITES[suite]
    if checkpoint is not None:
        model_id = checkpoint
    return SimpleNamespace(
        suite=suite,
        dataset_subdir=unnorm_key,
        pretrained_checkpoint=model_id,
        load_in_8bit=False,
        load_in_4bit=False,
        use_film=False,
        num_images_in_input=2,        # 3rd-person + wrist (LIBERO OFT default)
        use_proprio=True,
        center_crop=True,             # OFT-LIBERO trained with random-crop aug
        use_l1_regression=True,
        use_diffusion=False,
        lora_rank=32,                 # unused on hub path, set for safety
        unnorm_key=unnorm_key,
    )


def load_oft(cfg=None):
    """Load VLA + processor + L1 action head + proprio projector."""
    from experiments.robot.openvla_utils import (
        get_vla,
        get_processor,
        get_action_head,
        get_proprio_projector,
    )
    from prismatic.vla.constants import PROPRIO_DIM

    cfg = cfg or build_cfg()
    print("Loading VLA ...")
    vla = get_vla(cfg)
    processor = get_processor(cfg)
    action_head = get_action_head(cfg, vla.llm_dim)
    proprio_projector = get_proprio_projector(cfg, vla.llm_dim, PROPRIO_DIM)
    vla.eval()
    return cfg, vla, processor, action_head, proprio_projector


def load_episodes(suite="spatial", n_episodes=1):
    """Return list of episodes; each is a list of step dicts (numpy)."""
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    import tensorflow_datasets as tfds
    from huggingface_hub import snapshot_download

    subdir = SUITES[suite][1]
    local_dir = snapshot_download(repo_id=DATASET_REPO, repo_type="dataset")
    builder_dir = os.path.join(local_dir, subdir, "1.0.0")
    builder = tfds.builder_from_directory(builder_dir=builder_dir)
    ds = builder.as_dataset(split="train")

    episodes = []
    for i, ep in enumerate(ds):
        if i >= n_episodes:
            break
        steps = []
        instruction = None
        for st in ep["steps"]:
            if instruction is None:
                instruction = st["language_instruction"].numpy().decode("utf-8")
            steps.append({
                "image": st["observation"]["image"].numpy(),
                "wrist_image": st["observation"]["wrist_image"].numpy(),
                "state": st["observation"]["state"].numpy().astype(np.float32),
                "action": st["action"].numpy().astype(np.float32),
            })
        episodes.append({"instruction": instruction, "steps": steps})
    return episodes


def predict_chunk(cfg, vla, processor, action_head, proprio_projector, step, task_label):
    """Run the real OFT forward; returns (NUM_ACTIONS_CHUNK, 7) unnormalized actions."""
    from experiments.robot.openvla_utils import get_vla_action
    from experiments.robot.robot_utils import normalize_gripper_action, invert_gripper_action

    obs = {
        "full_image": step["image"],
        "wrist_image": step["wrist_image"],
        "state": step["state"].copy(),   # normalized in-place downstream
    }
    actions = get_vla_action(
        cfg, vla, processor, obs, task_label,
        action_head=action_head,
        proprio_projector=proprio_projector,
    )
    actions = np.stack(actions)  # (chunk, 7)
    # Same gripper post-processing the real eval/execution applies.
    actions = normalize_gripper_action(actions, binarize=True)
    actions = invert_gripper_action(actions)
    return actions


def _main():
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK

    cfg, vla, processor, action_head, proprio_projector = load_oft()
    episodes = load_episodes(n_episodes=1)
    ep = episodes[0]
    steps = ep["steps"]
    instr = ep["instruction"]
    print(f"\nEpisode: '{instr}'  ({len(steps)} steps)")

    # Aggregate over the episode (every Nth step) — single-step gripper flips are
    # noisy, so we separate pose dims (0-5) from the binary gripper dim (6).
    np.set_printoptions(precision=3, suppress=True)
    pose_abs, grip_match, n = np.zeros(6), 0, 0
    first0 = min(20, len(steps) - NUM_ACTIONS_CHUNK - 1)
    for t in range(0, len(steps) - NUM_ACTIONS_CHUNK, 10):
        pred = predict_chunk(cfg, vla, processor, action_head, proprio_projector, steps[t], instr)
        gt = np.stack([steps[t + k]["action"] for k in range(NUM_ACTIONS_CHUNK)])
        pose_abs += np.abs(pred[:, :6] - gt[:, :6]).mean(axis=0)
        grip_match += float(np.mean(np.sign(pred[:, 6]) == np.sign(gt[:, 6])))
        n += 1
        if t == first0:
            print(f"\nexample step {t}:\n  pred[0]: {pred[0]}\n  gt  [0]: {gt[0]}")

    pose_mae = pose_abs / n
    print(f"\n--- aggregate over {n} steps ---")
    print(f"per-dim pose MAE (x y z r p yaw): {pose_mae}")
    print(f"mean pose MAE: {pose_mae.mean():.4f}   gripper sign-acc: {grip_match / n:.3f}")
    ok = pose_mae.mean() < 0.15 and (grip_match / n) > 0.8
    print("\nMILESTONE OK — OFT predictions track ground truth" if ok
          else "\nCHECK: errors higher than expected")


if __name__ == "__main__":
    _main()
