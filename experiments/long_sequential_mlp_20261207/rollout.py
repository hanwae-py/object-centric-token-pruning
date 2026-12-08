#!/usr/bin/env python3
"""Collect Long supervision from fresh simulator resets or evaluate frozen scorers."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(MUJOCO_GL="egl", TF_CPP_MIN_LOG_LEVEL="3", _CHECK_PEFT="0", HF_HUB_OFFLINE="1")
ROOT = Path(os.environ.get("OFT_BASE", "/workspace/openvla_oft"))
sys.path[:0] = [str(ROOT / p) for p in ("repo", "LIBERO", "pruning/lib", "pruning/eval")]

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from mujoco import mjtObj
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

from scorer import BUDGETS, PATCHES, PHASES, ROLES, LongScorer, ProgressTracker, keep_mask, preferred_order
from sr_mlp_variants_50t import (
    AdpGate, benchmark, build_cfg, build_inputs, build_step, get_libero_env, invert_gripper_action,
    load_oft, normalize_gripper_action,
)
from experiments.robot import openvla_utils
from libero.libero import get_libero_path
from prune_forward import predict_action_pruned
from render_detector_pilot import CAMERAS, GRID, PATCH, SOURCE_SIZE, OffScreenRenderEnv, prepare_geom_ids, settle


MODEL_ID = "moojink/openvla-7b-oft-finetuned-libero-10"
REVISION = "95220f9a3421a7ff12d4218e73d09ade830fa9a3"
MAX_STEPS = 520


def load_long_policy():
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    repo = cache / ("models--" + MODEL_ID.replace("/", "--"))
    if (repo / "refs/main").read_text().strip() != REVISION:
        raise RuntimeError("LIBERO-Long cache revision differs from the matched run")
    # Keep the frozen evaluator's Hub code path and load only the verified cached revision.
    openvla_utils.model_is_on_hf_hub = lambda checkpoint: checkpoint == MODEL_ID
    return Policy(*load_oft(build_cfg("long", checkpoint=MODEL_ID)))


class Policy:
    def __init__(self, cfg, vla, processor, action_head, projector):
        self.cfg, self.vla, self.processor = cfg, vla, processor
        self.action_head, self.projector = action_head, projector
        self.keep = torch.ones(512, dtype=torch.bool, device="cuda")
        self.projected = None
        self.selector = None
        original = vla._process_vision_features

        def choose(*args, **kwargs):
            patches = original(*args, **kwargs)
            self.projected = patches[0].reshape(2, PATCHES, -1)
            if self.selector is not None:
                self.keep.copy_(self.selector(self.projected))
            return patches

        vla._process_vision_features = choose

    def __call__(self, step, instruction, selector=None):
        self.keep.fill_(True)
        self.selector = selector
        inputs, proprio = build_inputs(self.cfg, self.vla, self.processor, step, instruction)
        actions, kept = predict_action_pruned(self.vla, inputs, self.keep, proprio, self.projector,
                                              self.action_head, self.cfg.unnorm_key)
        actions = invert_gripper_action(normalize_gripper_action(np.stack(actions), binarize=True))
        return actions, kept


def stages(env):
    goals = [tuple(state) for state in env.env.parsed_problem["goal_state"]]
    closing = [state for state in goals if state[0] == "close"]
    placements = [state for state in goals if state[0] in ("in", "on")]
    if closing:
        # Drawer and microwave must be opened before placing, then closed.
        goals = [("open", closing[0][1]), *placements, *closing]
    if not 1 <= len(goals) <= PHASES or any(state[0] not in ("in", "on", "open", "close", "turnon")
                                            for state in goals):
        raise ValueError(f"Unsupported LIBERO-Long subgoals: {goals}")
    return goals


def completed(env, goals):
    # The benchmark owns the success definitions, including support and region relations.
    return np.asarray([env.env._eval_predicate(goal) for goal in goals], dtype=np.float32)


class PatchTeacher:
    def __init__(self, env, goals):
        self.sim, self.goals = env.sim, goals
        self.model = self.sim.model
        self.instances = env.env.model.instances_to_ids
        self.parts = env.env.object_sites_dict
        self.hand = [i for i in range(self.model.ngeom)
                     if (self.model.body_id2name(self.model.geom_bodyid[i]) or "").startswith("gripper0_")]

    def region(self, name, geom_ids, camera, predicate):
        if name not in self.parts:
            ids = self.instances[name]["geom"]
            if predicate in ("open", "close", "turnon"):
                keys = ("knob", "switch", "button") if predicate == "turnon" else ("door", "handle")
                part = [idx for idx in ids if any(key in (
                    (self.model.geom_id2name(idx) or "") + " " +
                    (self.model.body_id2name(self.model.geom_bodyid[idx]) or "")
                ).lower() for key in keys)]
                ids = part or ids
            return np.isin(geom_ids, ids)

        site = self.model.site_name2id(name)
        site_body = self.model.site_bodyid[site]
        moving = np.flatnonzero(np.asarray(self.model.geom_bodyid) == site_body)
        part = np.isin(geom_ids, moving) if "cabinet" in name else np.zeros_like(geom_ids, dtype=bool)
        if predicate in ("open", "close") and part.any():
            return part
        # Project region geometry, including empty table regions and inner fixture sites.
        pos = self.sim.data.site_xpos[site]
        rot = self.sim.data.site_xmat[site].reshape(3, 3)
        size = np.clip(self.model.site_size[site], .015, .10)
        corners = np.asarray([(x, y, 0) for x in (-1, 1) for y in (-1, 1)]) * size
        world = pos + corners @ rot.T
        extrinsic = get_camera_extrinsic_matrix(self.sim, camera)
        intrinsics = get_camera_intrinsic_matrix(self.sim, camera, SOURCE_SIZE, SOURCE_SIZE)
        points = (world - extrinsic[:3, 3]) @ extrinsic[:3, :3]
        mask = np.zeros_like(geom_ids, dtype=np.uint8)
        if (points[:, 2] > .02).all():
            pixels = points @ intrinsics.T
            xy = pixels[:, :2] / pixels[:, 2:3]
            xy[:, 1] = SOURCE_SIZE - 1 - xy[:, 1]  # raw rendered array uses bottom-up rows
            hull = cv2.convexHull(xy.round().astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
        return mask.astype(bool) | part

    def labels(self):
        labels = np.zeros((2, PATCHES, ROLES), dtype=np.uint8)
        for view, camera in enumerate(CAMERAS.values()):
            raw = self.sim.render(SOURCE_SIZE, SOURCE_SIZE, camera_name=camera, segmentation=True)
            geom_ids = np.where(raw[..., 0] == int(mjtObj.mjOBJ_GEOM), raw[..., 1], -1)
            masks = [np.isin(geom_ids, self.hand)]
            for predicate, target, *destination in self.goals:
                masks.append(self.region(target, geom_ids, camera, predicate))
                masks.append(self.region(destination[0], geom_ids, camera, predicate) if destination
                             else np.zeros_like(geom_ids, dtype=bool))
            for role, mask in enumerate(masks):
                pixels = prepare_geom_ids(mask.astype(np.int32)).reshape(GRID, PATCH, GRID, PATCH)
                labels[view, :, role] = pixels.sum(axis=(1, 3)).reshape(-1) >= 8
        return labels


def padded_completion(state):
    return np.pad(state, (0, PHASES - len(state)), constant_values=-1)


def live_state(step):
    return torch.as_tensor(step["state"], dtype=torch.float32, device="cuda")[None]


RECORD_HOOK = None  # optional callable(env, goals, step, keep, phase, chunk) on pruned calls
PROJECTED_MARKED = []  # marked-patch counts per projected call and view, for auditing
GRID_CENTER = torch.stack(torch.meshgrid(torch.arange(16.), torch.arange(16.), indexing="ij"), -1).reshape(-1, 2)


def top_budget(score):
    keep = torch.zeros((2, PATCHES), dtype=torch.bool, device=score.device)
    for view, budget in enumerate(BUDGETS):
        keep[view, score[view].topk(budget).indices] = True
    return keep.flatten()


def center_mask(device):
    distance = (GRID_CENTER - 7.5).norm(dim=1).to(device)
    return top_budget(torch.stack([-distance, -distance]))


def random_mask(device, task_id, init_id, chunk):
    generator = torch.Generator().manual_seed(1_000_003 * task_id + 1009 * init_id + chunk)
    return top_budget(torch.rand((2, PATCHES), generator=generator).to(device))


def all_subgoals_mask(role_probabilities, phase_count):
    """Same scorer, no progress tracking: every subgoal's target and destination at once."""
    hand = role_probabilities[..., 0]
    active = torch.stack([torch.maximum(role_probabilities[..., 1 + 2 * p], .93 * role_probabilities[..., 2 + 2 * p])
                          for p in range(phase_count)]).amax(0)
    context = F.max_pool2d(active.reshape(2, 1, 16, 16), 3, stride=1, padding=1).reshape(2, PATCHES)
    return top_budget(active + .5 * hand + .25 * context)


def object_points(env, goals):
    """World positions of every task object and region named by any subgoal (no hand, no route)."""
    sim, model = env.sim, env.sim.model
    instances, parts = env.env.model.instances_to_ids, env.env.object_sites_dict
    points = []
    for _, *names in goals:
        for name in names:
            if name in parts:
                points.append(sim.data.site_xpos[model.site_name2id(name)].copy())
            elif name in instances:
                points.append(np.asarray(sim.data.geom_xpos[instances[name]["geom"]]).mean(0))
    return points


def projected_mask(env, goals, device):
    """Patches closest to the projected task objects of all subgoals, from privileged positions."""
    scores = []
    for camera in CAMERAS.values():
        extrinsic = get_camera_extrinsic_matrix(env.sim, camera)
        intrinsics = get_camera_intrinsic_matrix(env.sim, camera, SOURCE_SIZE, SOURCE_SIZE)
        canvas = np.zeros((SOURCE_SIZE, SOURCE_SIZE), dtype=np.uint8)
        for world in object_points(env, goals):
            point = (world - extrinsic[:3, 3]) @ extrinsic[:3, :3]
            if point[2] <= .02:
                continue
            pixel = point @ intrinsics.T
            x, y = pixel[:2] / pixel[2]
            cv2.circle(canvas, (int(round(x)), int(round(SOURCE_SIZE - 1 - y))), 6, 1, -1)
        patches = prepare_geom_ids(canvas.astype(np.int32)).reshape(GRID, PATCH, GRID, PATCH).sum(axis=(1, 3)).reshape(-1) > 0
        marked = torch.as_tensor(np.flatnonzero(patches))
        PROJECTED_MARKED.append(len(marked))
        if len(marked):
            distance = torch.cdist(GRID_CENTER, GRID_CENTER[marked]).amin(1)
        else:  # no task object in view: fall back to the image center
            distance = (GRID_CENTER - 7.5).norm(dim=1)
        scores.append(-distance)
    return top_budget(torch.stack(scores).to(device))


def run_episode(env, policy, task, task_id, obs, *, mode, model=None, thresholds=None, stride=1, capped=True,
                selector="sequential", oracle_progress=False, natural_order=False, init_id=0):
    goals = stages(env)
    teacher = PatchTeacher(env, goals) if mode in ("collect", "oracle") else None
    order = tuple(range(len(goals))) if natural_order else preferred_order(task_id, len(goals))
    tracker = ProgressTracker([goal[0] for goal in goals], thresholds, order=order)
    gate = AdpGate(window=3, initial_state=0, limit_consecutive_pruned=capped, max_consecutive_pruned=3)
    step_count = chunk = streak = 0
    kept_history, phase_history = [], []
    features, labels, progress, proprio = [], [], [], []
    done = False
    task_tensor = torch.tensor([task_id], device="cuda")
    while step_count < MAX_STEPS and not done:
        step = build_step(obs)
        gated = bool(gate.state())
        gate.observe(obs["robot0_eef_pos"])

        def select(patches):
            if mode == "oracle":
                scores = torch.as_tensor(teacher.labels(), device=patches.device, dtype=torch.float32) if gated else None
                phase = tracker.update(completed(env, goals), oracle=True)
            elif selector in ("random", "center", "projected"):
                phase = -1
                if not gated:
                    phase_history.append(phase)
                    return torch.ones(512, dtype=torch.bool, device=patches.device)
                phase_history.append(phase)
                if selector == "random":
                    return random_mask(patches.device, task_id, init_id, chunk)
                if selector == "center":
                    return center_mask(patches.device)
                return projected_mask(env, goals, patches.device)
            else:
                with torch.inference_mode():
                    role_logits, completion_logits = model(patches[None], task_tensor, live_state(step))
                    scores = role_logits[0].sigmoid()
                    if oracle_progress:
                        phase = tracker.update(completed(env, goals), oracle=True)
                    else:
                        phase = tracker.update(completion_logits[0].sigmoid().cpu().numpy())
            phase_history.append(phase)
            if not gated:
                return torch.ones(512, dtype=torch.bool, device=patches.device)
            if selector == "all_subgoals":
                return all_subgoals_mask(scores, len(goals))
            keep = keep_mask(scores, phase, future_phase=tracker.next_pending(phase))
            if RECORD_HOOK is not None:  # figure recording only; does not change the selection
                RECORD_HOOK(env, goals, step, keep, phase, chunk)
            return keep

        actions, kept = policy(step, task.language, None if mode == "collect" else select)
        if mode == "collect" and chunk % stride == 0:
            features.append(policy.projected.to(device="cpu", dtype=torch.float16).numpy())
            labels.append(teacher.labels())
            progress.append(padded_completion(completed(env, goals)))
            proprio.append(step["state"])
        if mode != "collect":
            assert kept == (sum(BUDGETS) if gated else 512)
            streak = streak + 1 if gated else 0
            assert streak <= 3 or not capped
        kept_history.append(kept)
        chunk += 1
        for action in actions:
            obs, _, done, _ = env.step(action.tolist())
            gate.observe(obs["robot0_eef_pos"])
            step_count += 1
            if done or step_count >= MAX_STEPS:
                break
        gate.close_and_decide()

    if mode == "collect":
        # Include post-completion frames, especially for a final closing or placement predicate.
        step = build_step(obs)
        policy(step, task.language)
        features.append(policy.projected.to(device="cpu", dtype=torch.float16).numpy())
        labels.append(teacher.labels())
        progress.append(padded_completion(completed(env, goals)))
        proprio.append(step["state"])
        return dict(features=np.stack(features), labels=np.stack(labels), progress=np.stack(progress),
                    proprio=np.stack(proprio), success=bool(done), task=task_id)
    marked = list(PROJECTED_MARKED)
    PROJECTED_MARKED.clear()
    return dict(projected_marked=marked, success=bool(done), chunks=chunk, tokens_removed=512 * chunk - sum(kept_history),
                phases=phase_history, final_predicates=completed(env, goals).astype(bool).tolist())


def run(args):
    bench = benchmark.get_benchmark_dict()["libero_10"]()
    policy = load_long_policy()
    model = thresholds = None
    if args.mode == "learned":
        weights = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
        model = LongScorer(**weights["model_kwargs"]).cuda().eval()
        model.load_state_dict(weights["state_dict"])
        thresholds = weights["thresholds"]
    args.output.mkdir(parents=True, exist_ok=True)
    for task_id in args.tasks:
        task = bench.get_task(task_id)
        path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        if args.mode == "learned":
            env, _ = get_libero_env(task, "openvla", resolution=SOURCE_SIZE)
        else:
            env = OffScreenRenderEnv(bddl_file_name=str(path), hard_reset=False,
                                     camera_heights=SOURCE_SIZE, camera_widths=SOURCE_SIZE)
        try:
            episodes = []
            inits = None if args.mode == "collect" else bench.get_task_init_states(task_id)
            for case in args.cases:
                target = args.output / f"task_{task_id:02d}_seed_{case}.npz"
                if args.mode == "collect" and target.is_file():
                    continue
                if args.mode == "collect":
                    env.seed(case)
                elif args.mode == "oracle":
                    env.seed(0)
                env.reset()
                if inits is not None:
                    env.set_init_state(inits[case])
                obs = settle(env, 10)
                if args.mode != "learned" and env._label_sim is None:
                    env._install_label_renderer()
                result = run_episode(env, policy, task, task_id, obs, mode=args.mode, model=model,
                                     thresholds=thresholds, stride=args.stride, capped=not args.uncapped,
                                     selector=args.selector, oracle_progress=args.oracle_progress,
                                     natural_order=args.natural_order, init_id=case)
                if args.mode == "collect":
                    temporary = target.with_suffix(".next.npz")
                    np.savez(temporary, **result, seed=case)
                    temporary.replace(target)
                    print(f"{target.name} success={result['success']} frames={len(result['features'])} "
                          f"completed={(result['progress'] == 1).sum(axis=0).tolist()} "
                          f"patch positives={result['labels'].sum(axis=(0, 2)).tolist()}", flush=True)
                else:
                    episodes.append({"init_id": case, **result})
                    print(f"{args.mode} task={task_id} init={case} success={result['success']} "
                          f"final={result['final_predicates']}", flush=True)
            if args.mode != "collect":
                target = args.output / f"task_{task_id}.json"
                temporary = target.with_suffix(".next")
                temporary.write_text(json.dumps(dict(method=args.mode + args.tag + ("_uncapped" if args.uncapped else ""), suite="long", gpu=args.gpu,
                                                     task_id=task_id, checkpoint_revision=REVISION,
                                                     episodes=episodes), indent=2) + "\n")
                temporary.replace(target)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "oracle", "learned"))
    parser.add_argument("--tasks", nargs="+", type=int, choices=range(10), required=True)
    parser.add_argument("--cases", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--uncapped", action="store_true", help="ADP gate without the 3-call streak cap")
    parser.add_argument("--selector", default="sequential",
                        choices=("sequential", "all_subgoals", "random", "center", "projected"))
    parser.add_argument("--oracle-progress", action="store_true", help="active subgoal from simulator predicates")
    parser.add_argument("--natural-order", action="store_true", help="no hand-set subgoal order on task 8")
    args = parser.parse_args()
    args.tag = "".join(["" if args.selector == "sequential" else "_" + args.selector,
                        "_oracle_progress" if args.oracle_progress else "", "_natural_order" if args.natural_order else ""])
    if args.mode == "collect" and (not args.cases or any(case < 1000 for case in args.cases)):
        parser.error("Collection requires fresh reset seeds >= 1000")
    if args.mode != "collect" and args.cases is None:
        args.cases = list(range(50))
    if len(args.cases) != len(set(args.cases)):
        parser.error("Cases must be distinct")
    if args.mode != "collect" and any(not 0 <= case < 50 for case in args.cases):
        parser.error("Canonical initial state IDs are 0–49")
    if args.mode == "learned" and not args.checkpoint:
        parser.error("Learned evaluation requires --checkpoint")
    if args.stride < 1:
        parser.error("--stride must be positive")
    cv2.setNumThreads(1)
    started = time.perf_counter()
    run(args)
    print(f"Completed in {time.perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
