"""
Clean unified speed micro-benchmark (no rollouts). Answers: how much does vision-token
pruning actually cut latency, and where does it pay off (batch size).

Part 1 — full policy forward (predict_action_pruned), batch=1, at each token budget.
         (Pruning happens AFTER the vision encoder, so the encoder is a FIXED cost.)
Part 2 — decompose: image-prep, vision-encoder (fixed), and the rest.
Part 3 — raw Llama forward latency vs (#kept vision tokens, batch): shows batch scaling.

Run: docker exec -e CUDA_VISIBLE_DEVICES=0 ... python bench_speed_clean.py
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
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
BASE = os.environ.get("OFT_BASE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(BASE, "repo"), os.path.join(BASE, "pruning")]

import torch  # noqa: E402
_ol = torch.load
torch.load = lambda *a, **k: (k.setdefault("weights_only", False), _ol(*a, **k))[1]
import tensorflow as tf  # noqa: E402
tf.config.set_visible_devices([], "GPU")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from oft_infer import build_cfg, load_oft, COMBINED_CKPT  # noqa: E402
from prune_forward import build_inputs, predict_action_pruned  # noqa: E402


def sync():
    torch.cuda.synchronize()


def timeit(fn, iters=50, warmup=8):
    for _ in range(warmup):
        fn()
    sync(); t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return 1000.0 * (time.perf_counter() - t0) / iters      # ms/call


cfg, vla, proc, ah, pp = load_oft(build_cfg("spatial", checkpoint=COMBINED_CKPT))
from prismatic.vla.constants import PROPRIO_DIM  # noqa: E402
dev = next(vla.parameters()).device

# dummy step (content irrelevant for timing)
step = {"image": np.asarray(Image.new("RGB", (224, 224))),
        "wrist_image": np.asarray(Image.new("RGB", (224, 224))),
        "state": np.zeros(PROPRIO_DIM, np.float32)}
instr = "pick up the object and place it"

# ---------- Part 2 decompose (build once) ----------
t_prep = timeit(lambda: build_inputs(cfg, vla, proc, step, instr), iters=30)
inputs, proprio = build_inputs(cfg, vla, proc, step, instr)

@torch.inference_mode()
def vision_only():
    ie = vla.get_input_embeddings()(inputs["input_ids"])
    lang = ie.reshape(ie.shape[0], -1, ie.shape[2])
    return vla._process_vision_features(inputs["pixel_values"], lang, use_film=False)
t_vis = timeit(vision_only, iters=30)

print(f"\n== fixed costs (batch=1) ==")
print(f"  image preprocessing : {t_prep:6.1f} ms   (unchanged by pruning)")
print(f"  vision encoder      : {t_vis:6.1f} ms   (unchanged by pruning — prune happens AFTER it)")

# ---------- Part 1 full forward vs token budget (batch=1) ----------
print(f"\n== full policy forward (batch=1) vs vision tokens kept ==")
print(f"  {'kept/512':>9} | {'ms/forward':>11} | {'vs 512':>7}")
base = None
for keep in [int(x) for x in os.environ.get("BENCH_KEEPS", "512,405,366,360,333,318,256,205,154").split(",")]:
    km = np.zeros(512, bool); km[:keep] = True
    ms = timeit(lambda: predict_action_pruned(vla, inputs, km, proprio, pp, ah, cfg.unnorm_key), iters=40)
    if base is None:
        base = ms
    print(f"  {keep:>9} | {ms:>10.1f} | {base/ms:>6.2f}x")

# ---------- Part 3 raw Llama forward vs (tokens, batch) ----------
print(f"\n== raw Llama forward: ms/sample vs (vision tokens, batch) ==")
D = vla.llm_dim
NONVIS = 80                                   # ~prompt + proprio + action tokens
lm = vla.language_model
print(f"  {'vis tok':>7} | {'bs=1':>8} | {'bs=4':>8} | {'bs=8':>8}   (ms per sample)")
for vis in [512, 333, 154]:
    S = NONVIS + vis
    row = []
    for B in [1, 4, 8]:
        emb = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16)
        am = torch.ones(B, S, device=dev, dtype=torch.long)

        @torch.inference_mode()
        def run():
            return lm(inputs_embeds=emb, attention_mask=am, use_cache=False)
        ms = timeit(run, iters=30, warmup=6)
        row.append(ms / B)                     # per-sample
    print(f"  {vis:>7} | {row[0]:>7.1f} | {row[1]:>7.1f} | {row[2]:>7.1f}")

print("\ndone")
