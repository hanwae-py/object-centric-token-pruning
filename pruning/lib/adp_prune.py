"""
Faithful replication of VLA-ADP's static cross-modal token importance, computed on
our loaded OpenVLA-OFT model (same model + same formula => same keep mask as ADP).

ADP (chen7086/VLA-ADP), qk_layer=0 path:
  at layer L, q = q_proj(input_layernorm(text)), k = k_proj(input_layernorm(vision)),
  scores = q . k^T / sqrt(head_dim), importance = scores.mean over (batch, heads, text),
  keep top-K vision tokens per image (split budget by qk_keep_split, default [0.4, 0.6]).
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
import torch.nn.functional as F
from prismatic.vla.constants import IGNORE_INDEX

EMPTY_TOKEN = 29871


@torch.inference_mode()
def adp_embeddings(vla, inputs):
    """Return (language_embeddings, projected_patch_embeddings) as ADP computes them."""
    input_ids = inputs["input_ids"]; pixel_values = inputs["pixel_values"]; attention_mask = inputs["attention_mask"]
    if not torch.all(input_ids[:, -1] == EMPTY_TOKEN):
        input_ids = torch.cat((input_ids, torch.tensor([[EMPTY_TOKEN]], dtype=torch.long, device=input_ids.device)), dim=1)
    labels = input_ids.clone(); labels[:] = IGNORE_INDEX
    input_ids, attention_mask = vla._prepare_input_for_action_prediction(input_ids, attention_mask)
    labels = vla._prepare_labels_for_action_prediction(labels, input_ids)
    input_embeddings = vla.get_input_embeddings()(input_ids)
    all_actions_mask = vla._process_action_masks(labels)
    lang = input_embeddings[~all_actions_mask].reshape(input_embeddings.shape[0], -1, input_embeddings.shape[2])
    vis = vla._process_vision_features(pixel_values, lang, use_film=False)
    return lang, vis


@torch.inference_mode()
def adp_importance(vla, text_emb, vis_emb, layer_idx=0):
    layer = vla.language_model.model.layers[layer_idx]
    ht = layer.input_layernorm(text_emb)
    hv = layer.input_layernorm(vis_emb)
    attn = layer.self_attn
    q = F.linear(ht, attn.q_proj.weight, getattr(attn.q_proj, "bias", None))
    k = F.linear(hv, attn.k_proj.weight, getattr(attn.k_proj, "bias", None))
    nh = vla.language_model.config.num_attention_heads
    hd = vla.language_model.config.hidden_size // nh
    def sh(x):
        B, S, H = x.shape
        return x.view(B, S, nh, hd).permute(0, 2, 1, 3).contiguous()
    q, k = sh(q), sh(k)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / (hd ** 0.5))
    return scores.mean(dim=(0, 1, 2)).float().cpu().numpy()  # (V,)


def adp_keep_mask(vla, inputs, keep_ratio, qk_layer=0, split=(0.4, 0.6),
                  per_image=256, num_images=2):
    """Return bool keep mask (num_images*per_image,) matching ADP's top-K-per-image."""
    lang, vis = adp_embeddings(vla, inputs)
    imp = adp_importance(vla, lang, vis, qk_layer)
    V = num_images * per_image
    keep_total = max(1, int(round(V * keep_ratio)))
    w = list(split) if split and len(split) == num_images else [1.0] * num_images
    s = sum(w); norm = [x / s for x in w]
    per_keep = [max(1, int(round(keep_total * p))) for p in norm]
    mask = np.zeros(V, dtype=bool)
    for i in range(num_images):
        a, b = i * per_image, (i + 1) * per_image
        k_i = min(per_keep[i], per_image)
        idx = np.argpartition(-imp[a:b], k_i - 1)[:k_i]
        mask[a + idx] = True
    return mask
