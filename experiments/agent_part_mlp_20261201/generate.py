#!/usr/bin/env python3
"""Generate role-specific agent labels on unpruned LIBERO rollouts."""

import argparse
import os
from pathlib import Path
import sys

os.environ.update(MUJOCO_GL="egl", TF_CPP_MIN_LOG_LEVEL="3", _CHECK_PEFT="0")
ROOT = Path(os.environ.get("OFT_BASE", "/workspace/openvla_oft"))
PRUNE = ROOT / "pruning"
sys.path[:0] = [str(ROOT / "repo"), str(ROOT / "LIBERO"),
                *(str(PRUNE / name) for name in ("lib", "eval", "video", "mlp"))]

import cv2
import numpy as np
import torch
from mujoco import mjtObj

from render_detector_pilot import OffScreenRenderEnv, benchmark, get_libero_path, prepare_geom_ids, settle, tf
from render_goal3_part_gt import CAMERA, DRAWERS, FIXTURE, GRID, MIN_PIXELS, PATCH, SOURCE_SIZE
from render_goal3_part_gt import cabinet_regions, gripper_regions, patch_coverage, world_pixels
from experiments.robot.libero.libero_utils import get_libero_image, get_libero_wrist_image, quat2axisangle
from experiments.robot.openvla_utils import resize_image_for_policy
from gt_oracle import parse_obj_of_interest
from oft_infer import COMBINED_CKPT, SUITES, build_cfg, load_oft
from prune_forward import predict_chunk_pruned
from video_ours_waist_gate import cover, dilate_patches


HEADS = ("target", "goal", "hand", "route", "closed_drawer_border")
MAX_STEPS = {"spatial": 220, "object": 280, "goal": 300}
DRAWER_NAMES = {f"{FIXTURE}_{name}_region": name for name in DRAWERS}
CLOSED_NEAR_M = -.02


class Oracle:
    def __init__(self, env, cfg, names, instruction):
        self.sim = env.sim
        self.cfg = cfg
        self.instances = env.env.model.instances_to_ids
        self.target = names[0]
        self.destination = names[-1] if len(names) > 1 else None
        self.drawer_first = instruction.lower().startswith("open ") and self.destination in DRAWER_NAMES
        self.drawer_states = env.env.object_states_dict

    def labels(self):
        sim = self.sim
        layers = sim.render(SOURCE_SIZE, SOURCE_SIZE, camera_name=CAMERA, segmentation=True)
        raw = np.where(layers[..., 0] == int(mjtObj.mjOBJ_GEOM), layers[..., 1], -1)
        _, depth = sim.render(SOURCE_SIZE, SOURCE_SIZE, camera_name=CAMERA, depth=True)
        world = world_pixels(sim, depth)
        hand_masks, _ = gripper_regions(sim, raw, world)
        hand = self.grid(hand_masks["gripper_lower_palm_and_jaws"])
        target, goal = self.target, self.destination
        if self.drawer_first:
            opened = self.drawer_states[self.destination].is_open()
            if not opened:
                target, goal = self.destination, None
        cabinet = {}
        if any(role and role.startswith(FIXTURE) for role in (target, goal)):
            cabinet = cabinet_regions(sim, raw, world, self.instances[FIXTURE]["geom"])
        target_core, target_halo = self.region(target, raw, cabinet)
        goal_core, goal_halo = self.region(goal, raw, cabinet)
        route = self.route(hand, target_core, goal_core)
        labels = np.stack((target_core, goal_core, hand, route, target_halo | goal_halo), axis=-1)
        return labels.reshape(256, len(HEADS)).astype(np.uint8), (target_halo | goal_halo).reshape(-1)

    @staticmethod
    def grid(mask):
        cropped = prepare_geom_ids(mask.astype(np.int32)).astype(bool)
        return (patch_coverage(cropped) >= MIN_PIXELS).reshape(GRID, GRID)

    def region(self, name, raw, cabinet):
        empty = np.zeros((GRID, GRID), dtype=bool)
        if name is None:
            return empty, empty
        if name in DRAWER_NAMES:
            drawer = DRAWER_NAMES[name]
            joint = float(self.sim.data.get_joint_qpos(f"{FIXTURE}_{drawer}_level"))
            closed = joint >= CLOSED_NEAR_M
            key = f"{drawer}_front_and_handle" if closed else f"{drawer}_drawer"
            core = self.grid(cabinet[key])
            halo = dilate_patches(core, 1) & ~core if closed and drawer in ("top", "middle") else empty
            return core, halo
        if name == f"{FIXTURE}_top_side":
            return self.grid(cabinet["cabinet_top_surface"]), empty
        if name in self.instances:
            return self.grid(np.isin(raw, self.instances[name]["geom"])), empty
        return cover(self.cfg, self.sim, [name], CAMERA), empty

    @staticmethod
    def route(*regions):
        centers = []
        for region in regions:
            coords = np.argwhere(region)
            if len(coords):
                centers.append(tuple(np.rint((coords.mean(axis=0)[::-1] + .5) * PATCH).astype(int)))
        path = np.zeros((GRID * PATCH, GRID * PATCH), dtype=np.uint8)
        for start, end in zip(centers, centers[1:]):
            cv2.line(path, start, end, 1, 4)
        return (patch_coverage(path) > 0).reshape(GRID, GRID)


def rollout(cfg, policy, bench, suite, task_id, init, output):
    vla, processor, action_head, projector, captured = policy
    task = bench.get_task(task_id)
    path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(path), hard_reset=False, camera_heights=SOURCE_SIZE,
                             camera_widths=SOURCE_SIZE)
    try:
        env.seed(0)
        env.reset()
        env.set_init_state(bench.get_task_init_states(task_id)[init])
        obs = settle(env, 10)
        env._install_label_renderer()
        oracle = Oracle(env, cfg, parse_obj_of_interest(path), task.language)
        features, labels, halos = [], [], []
        full = np.ones(512, dtype=bool)
        steps = 0
        done = False
        while steps < MAX_STEPS[suite] and not done:
            step = {"image": resize_image_for_policy(get_libero_image(obs), 224),
                    "wrist_image": resize_image_for_policy(get_libero_wrist_image(obs), 224),
                    "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                             obs["robot0_gripper_qpos"])).astype(np.float32)}
            actions, _ = predict_chunk_pruned(cfg, vla, processor, action_head, projector, step, task.language, full)
            label, halo = oracle.labels()
            features.append(captured[0])
            labels.append(label)
            halos.append(halo)
            for action in actions:
                obs, _, done, _ = env.step(action.tolist())
                steps += 1
                if done or steps >= MAX_STEPS[suite]:
                    break
        temporary = output.with_suffix(".next.npz")
        np.savez(temporary, X=np.stack(features), y=np.stack(labels), closed_drawer_halo=np.stack(halos),
                 heads=np.asarray(HEADS), suite=suite, task=task_id, init=init, success=done,
                 instruction=task.language)
        temporary.replace(output)
        print(f"{output.name} frames={len(labels)} positives={np.sum(labels, axis=(0, 1))} "
              f"closed_drawer_halo={np.sum(halos)}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", required=True, help="Partitions as suite:first:last, inclusive")
    parser.add_argument("--inits", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    tf.config.set_visible_devices([], "GPU")
    original_torch_load = torch.load
    torch.load = lambda *a, **kw: original_torch_load(*a, **({"weights_only": False} | kw))
    args.output.mkdir(parents=True, exist_ok=True)
    cfg, vla, processor, action_head, projector = load_oft(build_cfg("spatial", checkpoint=COMBINED_CKPT))
    original = vla._process_vision_features
    captured = [None]

    def collect(*values, **options):
        result = original(*values, **options)
        captured[0] = result[0, :256].detach().to(device="cpu", dtype=torch.float16).numpy()
        return result

    vla._process_vision_features = collect
    policy = (vla, processor, action_head, projector, captured)
    for job in args.jobs:
        suite, first, last = job.split(":")
        cfg.suite = suite
        cfg.dataset_subdir = cfg.unnorm_key = SUITES[suite][1]
        bench = benchmark.get_benchmark_dict()[f"libero_{suite}"]()
        for task in range(int(first), int(last) + 1):
            for init in args.inits:
                path = args.output / f"{suite}_t{task:02d}_i{init:02d}.npz"
                if not path.exists():
                    rollout(cfg, policy, bench, suite, task, init, path)


if __name__ == "__main__":
    main()
