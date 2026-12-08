#!/usr/bin/env python3
"""Train phase-conditioned patch and completion heads on fresh LIBERO-Long trajectories."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scorer import PHASES, ROLES, LongScorer, ProgressTracker, keep_mask, preferred_order


def load_split(data_dir, seeds, device):
    features, labels, progress, proprio, tasks = [], [], [], [], []
    sizes = []
    succeeded = 0
    for task in range(10):
        for seed in seeds:
            path = data_dir / f"task_{task:02d}_seed_{seed}.npz"
            with np.load(path) as data:
                x, y, p, s = (data[key] for key in ("features", "labels", "progress", "proprio"))
                n = len(x)
                if (x.shape != (n, 2, 256, 4096) or y.shape != (n, 2, 256, ROLES)
                        or p.shape != (n, PHASES) or s.shape != (n, 8)
                        or int(data["task"]) != task or int(data["seed"]) != seed):
                    raise ValueError(f"Unexpected feature, label or provenance data in {path}")
                features.append(torch.from_numpy(x).to(device))
                labels.append(torch.from_numpy(y).to(device))
                progress.append(torch.from_numpy(p).to(device))
                proprio.append(torch.from_numpy(s).to(device))
                tasks.append(torch.full((n,), task, device=device, dtype=torch.long))
                sizes.append(n)
                succeeded += bool(data["success"])
    return tuple(torch.cat(tensors) for tensors in (features, labels, progress, proprio, tasks)), sizes, succeeded


def positive_weight(target, dims):
    negatives = (target == 0).sum(dim=dims)
    positives = (target == 1).sum(dim=dims)
    return (negatives / positives.clamp_min(1)).clamp(1, 35)


def loss_for_batch(model, batch, role_weight, progress_weight):
    x, y, p, s, task = batch
    patch_logits, progress_logits = model(x, task, s)
    valid_phase = p >= 0
    valid_role = torch.cat((torch.ones_like(valid_phase[:, :1]), valid_phase.repeat_interleave(2, dim=1)), dim=1)
    patch_loss = F.binary_cross_entropy_with_logits(patch_logits, y.float(), pos_weight=role_weight,
                                                   reduction="none")
    patch_loss = (patch_loss * valid_role[:, None, None]).sum() / (valid_role.sum() * 512)
    progress_loss = F.binary_cross_entropy_with_logits(progress_logits, p.clamp_min(0), pos_weight=progress_weight,
                                                      reduction="none")
    progress_loss = (progress_loss * valid_phase).sum() / valid_phase.sum()
    return patch_loss + progress_loss


def f1_for(score, truth, threshold):
    predicted = score >= threshold
    return float(2 * (predicted & truth).sum() / max(1, int(predicted.sum() + truth.sum())))


@torch.inference_mode()
def evaluate(model, data, lengths, batch_size):
    model.eval()
    x, y, p, s, task = data
    role_probabilities, completion_probabilities = [], []
    for indices in torch.arange(len(x), device=x.device).split(batch_size):
        role, completion = model(x[indices], task[indices], s[indices])
        role_probabilities.append(role.sigmoid())
        completion_probabilities.append(completion.sigmoid().cpu().numpy())
    roles = torch.cat(role_probabilities)
    completion = np.concatenate(completion_probabilities)
    truth = p.cpu().numpy()
    thresholds, progress_scores = [], []
    for phase in range(PHASES):
        valid = truth[:, phase] >= 0
        positive = truth[valid, phase] == 1
        score = completion[valid, phase]
        if positive.any() and not positive.all():
            metric, threshold = max((f1_for(score, positive, t), float(t)) for t in np.linspace(.30, .90, 13))
            progress_scores.append(metric)
        else:
            threshold = .65
        thresholds.append(threshold)
    total = torch.zeros((2, 3), device=x.device)
    retained = torch.zeros_like(total)
    matched = offset = 0
    task_ids = task.tolist()
    for length in lengths:
        task_id = task_ids[offset]
        count = int((truth[offset] >= 0).sum())
        predicates = ("open", "in", "close") if task_id in (3, 9) else ("placement",) * count
        order = preferred_order(task_id, count)
        known = ProgressTracker(predicates, order=order)
        learned = ProgressTracker(predicates, thresholds, order=order)
        for frame in range(offset, offset + length):
            phase = known.update(truth[frame], oracle=True)
            inferred = learned.update(completion[frame])
            matched += phase == inferred
            positive = y[frame][..., [0, 1 + 2 * phase, 2 + 2 * phase]].bool()
            mask = keep_mask(roles[frame], phase, future_phase=known.next_pending(phase)).reshape(2, 256)
            total += positive.sum(dim=1)
            retained += (positive & mask[..., None]).sum(dim=1)
        offset += length
    coverage = (retained / total.clamp_min(1)).cpu().tolist()
    phase_accuracy = matched / len(x)
    return {"thresholds": thresholds, "progress_f1": progress_scores, "patch_recall_at_budget": coverage,
            "phase_agreement": phase_accuracy,
            "score": .5 * float(np.mean(coverage)) + .3 * phase_accuracy + .2 * float(np.mean(progress_scores or [0.0]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--validation-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    all_seeds = args.train_seeds + args.validation_seeds
    if len(all_seeds) != len(set(all_seeds)) or min(all_seeds) < 1000:
        parser.error("Training and validation require distinct fresh reset seeds >= 1000")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")

    started = time.perf_counter()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, _, train_successes = load_split(args.data, args.train_seeds, device)
    valid, val_lengths, val_successes = load_split(args.data, args.validation_seeds, device)
    print(f"Training frames={len(train[0])}; validation frames={len(valid[0])}; "
          f"unpruned successes={train_successes}/{10 * len(args.train_seeds)}, "
          f"{val_successes}/{10 * len(args.validation_seeds)}", flush=True)
    kwargs = {"input_dim": train[0].shape[-1], "hidden": 128}
    model = LongScorer(**kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    role_weight = positive_weight(train[1], (0, 2))[:, None]
    progress_weight = positive_weight(train[2], (0,))
    args.output.mkdir(parents=True, exist_ok=True)
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(train[0]), device=device).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, tuple(tensor[indices] for tensor in train), role_weight, progress_weight)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        metrics = {"epoch": epoch, "loss": float(total / len(train[0])),
                   **evaluate(model, valid, val_lengths, args.batch_size)}
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if best is None or metrics["score"] > best["score"]:
            best = metrics
            checkpoint = args.output / "long_sequential_mlp.pt"
            temporary = checkpoint.with_suffix(".next")
            torch.save({"model_kwargs": kwargs,
                        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                        "thresholds": metrics["thresholds"], "best": metrics}, temporary)
            temporary.replace(checkpoint)
    report = {"best": best, "epochs": history, "seconds": time.perf_counter() - started,
              "train_frames": len(train[0]), "validation_frames": len(valid[0]),
              "train_reset_seeds": args.train_seeds, "validation_reset_seeds": args.validation_seeds,
              "canonical_rollouts_used": 0}
    (args.output / "training_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
