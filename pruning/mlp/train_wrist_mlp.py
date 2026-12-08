"""
Train the WRIST importance MLP: per wrist patch embedding (4096) -> probability that the
patch is on the target/destination object. Binary classification (BCE with pos_weight for
the sparse positive class). Picks the decision threshold that maximizes val F1 (used at
inference to form the wrist keep set, before the halo dilation).

Same tiny arch as the agentview MLP (PruneMLP), output = 1 logit.
Output: wrist_mlp.pt  {state_dict, thr, hidden, in_dim}.

Run: python train_wrist_mlp.py --epochs 40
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
from train_prune_mlp import PruneMLP  # noqa: E402  (same arch, 1 logit out)

DATADIR = osp.join(BASE, "pruning", "wrist_mlp_data")
OUTPT = osp.join(BASE, "pruning", "wrist_mlp.pt")


def load_split(files):
    X, Y = [], []
    for f in files:
        d = np.load(f)
        X.append(d["X"].astype(np.float32)); Y.append(d["y"].astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


def prf(pred_bin, gt_bin):
    tp = float((pred_bin & gt_bin).sum()); fp = float((pred_bin & ~gt_bin).sum()); fn = float((~pred_bin & gt_bin).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9); f1 = 2 * p * r / (p + r + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)
    return p, r, f1, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATADIR)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=OUTPT)
    args = ap.parse_args()

    files = sorted(glob.glob(osp.join(args.data, "*.npz")))
    assert files, f"no data in {args.data}"
    rng = np.random.default_rng(0); rng.shuffle(files)
    nval = max(1, int(0.15 * len(files)))
    Xva, Yva = load_split(files[:nval]); Xtr, Ytr = load_split(files[nval:])
    pos_rate = float(Ytr.mean())
    pw = min(50.0, (1 - pos_rate) / max(pos_rate, 1e-4))
    print(f"files {len(files)} | train frames {Xtr.shape[0]} val {Xva.shape[0]} | pos_rate={pos_rate:.3f} pos_weight={pw:.1f}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = PruneMLP(4096, args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    Xtr_f = torch.from_numpy(Xtr.reshape(-1, 4096)); Ytr_f = torch.from_numpy(Ytr.reshape(-1))
    Xva_f = torch.from_numpy(Xva.reshape(-1, 4096)).to(dev); Yva_f = Yva.reshape(-1).astype(bool)
    n = Xtr_f.shape[0]

    best = -1.0
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]; xb = Xtr_f[idx].to(dev); yb = Ytr_f[idx].to(dev)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item() * xb.shape[0]
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(Xva_f)).cpu().numpy()
        # best-F1 threshold sweep
        bthr, bf1, bstats = 0.5, -1, None
        for thr in np.linspace(0.1, 0.9, 17):
            p, r, f1, iou = prf(prob >= thr, Yva_f)
            if f1 > bf1:
                bf1, bthr, bstats = f1, float(thr), (p, r, iou)
        print(f"ep{ep:02d} bce={tot/n:.4f}  val F1={bf1:.3f} @thr={bthr:.2f} (P={bstats[0]:.3f} R={bstats[1]:.3f} IoU={bstats[2]:.3f})", flush=True)
        if bf1 > best:
            best = bf1
            torch.save({"state_dict": model.state_dict(), "thr": bthr, "hidden": args.hidden, "in_dim": 4096}, args.out)
    print(f"\nbest val F1 = {best:.3f}  -> saved {args.out}")


if __name__ == "__main__":
    main()
