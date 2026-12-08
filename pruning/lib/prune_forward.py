"""
Token-pruning forward for OpenVLA-OFT.

`predict_action_pruned` mirrors OpenVLAForActionPrediction.predict_action exactly,
but drops visual-token rows of `projected_patch_embeddings` according to a boolean
keep-mask (True = keep) and passes the corrected NUM_PATCHES downstream so the
action-token positions stay aligned. Pruning happens AFTER vision features and
BEFORE the proprio token is appended; proprio + action tokens are never pruned.

Vision token layout (num_images_in_input=2): rows [0:256] = primary/3rd-person,
rows [256:512] = wrist. Each image is a 16x16 patch grid (row-major).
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

REPO = os.path.join(os.environ.get("OFT_BASE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "repo")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np
import torch

from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, IGNORE_INDEX

EMPTY_TOKEN = 29871  # the '' token inserted after ':' at training time


@torch.inference_mode()
def predict_action_pruned(vla, inputs, keep_mask, proprio, proprio_projector,
                          action_head, unnorm_key):
    """
    inputs: dict with input_ids, pixel_values, attention_mask (already on device).
    keep_mask: bool tensor/array of shape (num_vision_tokens,), True = keep.
               num_vision_tokens = get_num_patches() * num_images_in_input.
    Returns (actions[chunk,7] np.float32, num_kept_vision_tokens).
    """
    input_ids = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    attention_mask = inputs["attention_mask"]

    if not torch.all(input_ids[:, -1] == EMPTY_TOKEN):
        input_ids = torch.cat(
            (input_ids, torch.tensor([[EMPTY_TOKEN]], dtype=torch.long, device=input_ids.device)), dim=1
        )

    labels = input_ids.clone()
    labels[:] = IGNORE_INDEX
    NUM_PROMPT_TOKENS = input_ids.shape[-1] - 1

    input_ids, attention_mask = vla._prepare_input_for_action_prediction(input_ids, attention_mask)
    labels = vla._prepare_labels_for_action_prediction(labels, input_ids)

    input_embeddings = vla.get_input_embeddings()(input_ids)
    all_actions_mask = vla._process_action_masks(labels)
    language_embeddings = input_embeddings[~all_actions_mask].reshape(
        input_embeddings.shape[0], -1, input_embeddings.shape[2]
    )

    # Vision features: (B, num_patches*num_images, D)
    projected_patch_embeddings = vla._process_vision_features(pixel_values, language_embeddings, use_film=False)

    # ---- PRUNE visual tokens ----
    n_vis = projected_patch_embeddings.shape[1]
    km = torch.as_tensor(keep_mask, dtype=torch.bool, device=projected_patch_embeddings.device).reshape(-1)
    assert km.shape[0] == n_vis, f"keep_mask has {km.shape[0]} entries, expected {n_vis}"
    keep_idx = torch.nonzero(km, as_tuple=False).squeeze(-1)
    projected_patch_embeddings = projected_patch_embeddings[:, keep_idx, :]
    num_kept = int(keep_idx.numel())

    # Append proprio AFTER pruning (proprio token is never pruned)
    use_proprio = proprio_projector is not None and proprio is not None
    if use_proprio:
        proprio_t = torch.as_tensor(proprio).to(projected_patch_embeddings.device,
                                                 dtype=projected_patch_embeddings.dtype)
        projected_patch_embeddings = vla._process_proprio_features(
            projected_patch_embeddings, proprio_t, proprio_projector
        )

    NUM_PATCHES = num_kept + (1 if use_proprio else 0)

    normalized_actions, _ = vla._regression_or_discrete_prediction(
        input_embeddings, all_actions_mask, projected_patch_embeddings,
        attention_mask, labels, NUM_PATCHES, NUM_PROMPT_TOKENS, action_head,
    )
    actions = vla._unnormalize_actions(normalized_actions, unnorm_key)
    return actions, num_kept


def build_inputs(cfg, vla, processor, step, task_label, device="cuda:0"):
    """Replicate get_vla_action's input construction; returns (inputs, proprio)."""
    from experiments.robot.openvla_utils import prepare_images_for_vla, normalize_proprio

    images = prepare_images_for_vla([step["image"], step["wrist_image"]], cfg)
    primary = images.pop(0)
    prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
    inputs = processor(prompt, primary).to(device, dtype=torch.bfloat16)
    if images:
        wrist_inputs = [processor(prompt, im).to(device, dtype=torch.bfloat16) for im in images]
        inputs["pixel_values"] = torch.cat(
            [inputs["pixel_values"]] + [w["pixel_values"] for w in wrist_inputs], dim=1
        )

    proprio = None
    if cfg.use_proprio:
        proprio = normalize_proprio(step["state"].copy(), vla.norm_stats[cfg.unnorm_key]["proprio"])
    return inputs, proprio


def predict_chunk_pruned(cfg, vla, processor, action_head, proprio_projector,
                         step, task_label, keep_mask, device="cuda:0"):
    """Full pruned prediction with the same gripper post-processing as eval."""
    from experiments.robot.robot_utils import normalize_gripper_action, invert_gripper_action

    inputs, proprio = build_inputs(cfg, vla, processor, step, task_label, device)
    actions, num_kept = predict_action_pruned(
        vla, inputs, keep_mask, proprio, proprio_projector, action_head, cfg.unnorm_key
    )
    actions = normalize_gripper_action(actions, binarize=True)
    actions = invert_gripper_action(actions)
    return actions, num_kept


def num_vision_tokens(vla):
    return vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input()


# ---------------- sanity test ----------------
def _main():
    from oft_infer import load_oft, load_episodes, predict_chunk

    cfg, vla, processor, action_head, proprio_projector = load_oft()
    ep = load_episodes(1)[0]
    step, instr = ep["steps"][20], ep["instruction"]

    n_vis = num_vision_tokens(vla)
    print(f"num vision tokens = {n_vis}")
    np.set_printoptions(precision=3, suppress=True)

    # Reference (unpruned, via the original path)
    ref = predict_chunk(cfg, vla, processor, action_head, proprio_projector, step, instr)

    # keep ALL via pruned path -> must match reference
    keep_all = np.ones(n_vis, dtype=bool)
    full, nk = predict_chunk_pruned(cfg, vla, processor, action_head, proprio_projector, step, instr, keep_all)
    print(f"\nkeep_ratio=1.0  kept={nk}")
    print(f"  max|pruned-ref| = {np.abs(full - ref).max():.6f}  (should be ~0)")

    # keep 50% random
    rng = np.random.default_rng(0)
    km = np.zeros(n_vis, dtype=bool); km[rng.choice(n_vis, n_vis // 2, replace=False)] = True
    half, nk = predict_chunk_pruned(cfg, vla, processor, action_head, proprio_projector, step, instr, km)
    print(f"\nkeep_ratio=0.5 (random)  kept={nk}")
    print(f"  pred[0]={half[0]}")
    print(f"  max|half-ref| = {np.abs(half - ref).max():.4f}  (should be > 0, actions still finite)")
    print("\nPRUNING MECHANISM OK" if np.abs(full - ref).max() < 1e-4 and np.isfinite(half).all()
          else "\nCHECK pruning mechanism")


if __name__ == "__main__":
    _main()
