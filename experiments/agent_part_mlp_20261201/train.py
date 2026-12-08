#!/usr/bin/env python3
"""Train the separate agent scorer and report the validation patch metrics."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import GoalPriorityMLP
from selector import BUDGET, HEADS, RESERVATIONS, select


SUITES = ("spatial", "object", "goal")


def dataset(data_dir):
    rng = np.random.default_rng(0)
    splits = {"train": [], "validation": []}
    for suite in SUITES:
        names = [f"{suite}_t{task:02d}_i{init:02d}.npz" for task in range(10) for init in (0, 1)]
        pool = list(names)
        # Ensure both drawer subtypes appear in training and validation.
        validation = []
        if suite == "goal":
            for name in names[1::2]:
                with np.load(data_dir / name) as rollout:
                    instruction = str(rollout["instruction"]).lower()
                if instruction.startswith(("open the top drawer", "open the middle drawer")):
                    validation.append(name)
            if len(validation) != 2:
                raise ValueError(f"Expected two drawer validation rollouts, got {validation}")
        for name in validation:
            pool.remove(name)
        validation.extend(rng.choice(pool, size=3 - len(validation), replace=False).tolist())
        for name in names:
            p = data_dir / name
            if not p.is_file():
                raise ValueError(f"Expected training artifact {p}")
            splits["validation" if name in validation else "train"].append(p)
    return splits


def load(files, device):
    features, labels = [], []
    for file in files:
        with np.load(file) as data:
            x, y = data["X"], data["y"]
            if tuple(data["heads"]) != HEADS or x.shape != (*y.shape[:2], 4096) or y.shape[1:] != (256, len(HEADS)):
                raise ValueError(f"Unexpected patch dataset shape or roles in {file}")
            features.append(torch.from_numpy(x).to(device))
            labels.append(torch.from_numpy(y).to(device))
    return torch.cat(features), torch.cat(labels)


def validation(prob, truth):
    thresholds, report = [], {}
    for head, role in enumerate(HEADS):
        best_f1 = -1
        target = truth[:, head].astype(bool)
        for threshold in np.linspace(.1, .9, 17):
            prediction = prob[:, head] >= threshold
            tp = (prediction & target).sum()
            f1 = float(2 * tp / max(1, prediction.sum() + target.sum()))
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(threshold)
        thresholds.append(best_threshold)
        report[role] = {"f1": best_f1, "threshold": best_threshold, "positives": int(target.sum())}
    return thresholds, report


def budget_report(prob, labels, thresholds):
    predictions = prob.reshape(-1, 256, len(HEADS))
    truth = labels.reshape(predictions.shape).astype(bool)
    masks = np.stack([select(frame, thresholds) for frame in predictions])
    pos = truth.sum(axis=(0, 1))
    retained = (truth & masks[..., None]).sum(axis=(0, 1))
    return {"mean_tokens": float(masks.sum(axis=1).mean()),
            "budget": BUDGET, "role_reservations": dict(zip(HEADS, RESERVATIONS)),
            "coverage": {role: float(k / max(1, n)) for role, k, n in zip(HEADS, retained, pos)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    splits = dataset(args.data)
    x_train, y_train = load(splits["train"], device)
    x_val, y_val = load(splits["validation"], device)
    train_frames, val_frames = len(x_train), len(x_val)
    x_train, x_val = x_train.flatten(0, 1), x_val.flatten(0, 1)
    y_train, y_val = y_train.flatten(0, 1), y_val.flatten(0, 1)
    positives = y_train.float().mean(dim=0)
    if torch.any(positives == 0):
        raise ValueError(f"Missing labeled positives for a role in training: {positives.tolist()}")

    model = GoalPriorityMLP(heads=HEADS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - positives) / positives).clamp(max=50))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    scores = []
    best = None
    batch_size = 8192
    truth = y_val.cpu().numpy()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = torch.zeros((), device=device)
        for ids in torch.randperm(len(x_train), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_train[ids].float()), y_train[ids].float())
            loss.backward()
            optimizer.step()
            losses += loss.detach() * len(ids)
        model.eval()
        with torch.inference_mode():
            prob = torch.cat([model(x.float()).sigmoid() for x in x_val.split(batch_size)]).cpu().numpy()
        thresholds, heads = validation(prob, truth)
        macro = float(np.mean([metric["f1"] for metric in heads.values()]))
        record = {"epoch": epoch, "loss": float(losses / len(x_train)), "macro_f1": macro, "heads": heads}
        scores.append(record)
        print(json.dumps(record), flush=True)
        if best is None or macro > best["macro_f1"]:
            best = {**record, "budget_selection": budget_report(prob, truth, thresholds)}
            temporary = output / "agent_part_mlp.next"
            torch.save({"state_dict": model.state_dict(), "heads": HEADS, "thresholds": thresholds,
                         "in_dim": 4096, "hidden": 512, "view": "agent", "reservations": RESERVATIONS,
                         "budget": BUDGET, "best": best}, temporary)
            temporary.replace(output / "agent_part_mlp.pt")
    stats = {"best": best, "epochs": scores, "training_seconds": time.perf_counter() - start,
             "train_frames": train_frames, "validation_frames": val_frames,
             "splits": {key: [p.name for p in files] for key, files in splits.items()}}
    (output / "training_metrics.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
