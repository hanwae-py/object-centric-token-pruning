#!/usr/bin/env python3
"""Timing of the deployed scorers, exactly as called in eval/sr_mlp_variants_50t.predict_variant.

Per chunk: agent scorer on 256 projected patch embeddings, wrist scorer on 256, and the Dual-30 fixed keep
mask (top-62 + top-92). Input is (1, 512, 4096) bf16 cast to float32, as in the eval. CUDA events, batch 1,
median over many repetitions after warm-up. Parameter counts are printed too.
Run (container): CUDA_VISIBLE_DEVICES=1 python3 eval/time_scorers.py
"""
import json
import os
import os.path as osp
import sys

import torch

_PRUNE = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(_PRUNE, "mlp"))
sys.path.insert(0, osp.join(_PRUNE, "eval"))
from train_prune_mlp import PruneMLP  # noqa: E402


def load(path):
    w = torch.load(path, map_location="cpu")
    m = PruneMLP(w["in_dim"], w["hidden"]).cuda().eval()
    m.load_state_dict(w["state_dict"])
    return m


def topk_mask(s, k):
    m = torch.zeros_like(s, dtype=torch.bool)
    m[torch.topk(s, k).indices] = True
    return m


@torch.inference_mode()
def main(reps=2000, warm=200):
    amlp, wmlp = load(osp.join(_PRUNE, "prune_mlp.pt")), load(osp.join(_PRUNE, "wrist_mlp.pt"))
    params = {n: sum(p.numel() for p in m.parameters()) for n, m in (("agent", amlp), ("wrist", wmlp))}
    patches = torch.randn(1, 512, 4096, device="cuda", dtype=torch.bfloat16)

    def agent():
        return amlp(patches[0, :256].float())

    def wrist():
        return wmlp(patches[0, 256:].float())

    def chunk():
        a, w = agent(), wrist()
        return torch.cat((topk_mask(a, 62), topk_mask(w, 92)))

    out = {"gpu": torch.cuda.get_device_name(0), "params": params, "params_total": sum(params.values())}
    for name, fn in (("agent_scorer", agent), ("wrist_scorer", wrist), ("both_scorers_plus_topk", chunk)):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        out[name + "_ms"] = {"median": round(ts[len(ts) // 2], 4), "p10": round(ts[len(ts) // 10], 4),
                             "p90": round(ts[9 * len(ts) // 10], 4)}
    print(json.dumps(out, indent=1))
    dst = osp.join(_PRUNE, "portable_results", "scorer_timing.json")
    if os.access(osp.dirname(dst), os.W_OK):
        json.dump(out, open(dst, "w"), indent=1)
        print("wrote", dst)


if __name__ == "__main__":
    main()
