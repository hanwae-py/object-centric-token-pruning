"""
STAGE 2 — train the lightweight per-patch importance MLP (oracle distillation).

Input : agentview projected patch embedding (4096-d)   [from Stage 1 .npz]
Target: importance = exp(y / TAU), where y = hand_route_score (0 at object/route,
        negative = far). So target in (0,1], 1 = on the object/route.
Model : LayerNorm(4096) -> Linear(4096,H) -> GELU -> Dropout -> Linear(H,1)  (per patch)
Loss  : MSE on importance.
Metric: per-frame top-30% overlap (precision@keep) between predicted and GT importance —
        this is the deployment-relevant number (does the MLP keep the same patches the
        oracle would?). Train/val split is BY EPISODE FILE (no leakage).

Output: prune_mlp.pt  (state_dict + {tau, keep, hidden, in_dim}).

Run inside container:
  docker exec -e CUDA_VISIBLE_DEVICES=0 -e TF_CPP_MIN_LOG_LEVEL=3 \
    9a20cd5e3f04 python /workspace/openvla_oft/pruning/train_prune_mlp.py --epochs 30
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
import glob
import os
import os.path as osp
import sys

BASE = os.environ.get("OFT_BASE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(BASE, "pruning")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

DATADIR = osp.join(BASE, "pruning", "prune_mlp_data")
OUTPT = osp.join(BASE, "pruning", "prune_mlp.pt")


class PruneMLP(nn.Module):
    def __init__(self, in_dim=4096, hidden=512, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):                      # x: (..., in_dim)
        return self.net(x).squeeze(-1)         # (...)


def load_split(files, tau):
    X, IMP = [], []
    for f in files:
        d = np.load(f)
        X.append(d["X"].astype(np.float32))                    # (n,256,4096)
        IMP.append(np.exp(d["y"].astype(np.float32) / tau))    # (n,256) in (0,1]
    return np.concatenate(X), np.concatenate(IMP)


@torch.no_grad()
def topk_overlap(pred, gt, keep):
    """Mean per-frame overlap of top-keep patches. pred,gt: (F,256)."""
    F, P = pred.shape
    k = max(1, int(round(P * keep)))
    pi = np.argpartition(-pred, k - 1, axis=1)[:, :k]
    gi = np.argpartition(-gt, k - 1, axis=1)[:, :k]
    ov = [len(set(pi[i]) & set(gi[i])) / k for i in range(F)]
    return float(np.mean(ov))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATADIR)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--tau", type=float, default=40.0)
    ap.add_argument("--keep", type=float, default=0.30)
    ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=OUTPT)
    args = ap.parse_args()

    files = sorted(glob.glob(osp.join(args.data, "*.npz")))
    assert files, f"no data in {args.data}"
    rng = np.random.default_rng(0)
    rng.shuffle(files)
    nval = max(1, int(0.15 * len(files)))
    val_files, tr_files = files[:nval], files[nval:]
    print(f"files: {len(files)}  train {len(tr_files)}  val {len(val_files)}", flush=True)

    Xtr, Itr = load_split(tr_files, args.tau)                  # (Ntr,256,4096),(Ntr,256)
    Xva, Iva = load_split(val_files, args.tau)
    print(f"train frames {Xtr.shape[0]}  val frames {Xva.shape[0]}  ({Xtr.shape[0]*256} train patches)", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = PruneMLP(4096, args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.MSELoss()

    # flatten train patches
    Xtr_f = torch.from_numpy(Xtr.reshape(-1, 4096))
    Itr_f = torch.from_numpy(Itr.reshape(-1))
    Xva_t = torch.from_numpy(Xva).to(dev)                      # (Nva,256,4096)
    n = Xtr_f.shape[0]

    best = -1.0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            xb = Xtr_f[idx].to(dev); yb = Itr_f[idx].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * xb.shape[0]
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t).cpu().numpy()                    # (Nva,256)
        ov = topk_overlap(pv, Iva, args.keep)
        rnd = args.keep                                        # random baseline overlap ~= keep
        print(f"ep{ep:02d} mse={tot/n:.4f}  val top{int(args.keep*100)}% overlap={ov:.3f} (rand~{rnd:.2f})", flush=True)
        if ov > best:
            best = ov
            torch.save({"state_dict": model.state_dict(), "tau": args.tau, "keep": args.keep,
                        "hidden": args.hidden, "in_dim": 4096}, args.out)
    print(f"\nbest val top-{int(args.keep*100)}% overlap = {best:.3f}  -> saved {args.out}")


if __name__ == "__main__":
    main()
