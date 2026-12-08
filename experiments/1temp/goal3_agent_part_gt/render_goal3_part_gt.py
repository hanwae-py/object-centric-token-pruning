#!/usr/bin/env python3
"""Render visible cabinet-part and gripper patch labels in LIBERO-Goal task 3."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map,
)

from render_detector_pilot import (
    GRID, IMAGE_SIZE, PATCH, SOURCE_SIZE, OffScreenRenderEnv, benchmark, get_libero_path,
    overlay, prepare_geom_ids, prepare_rgb, settle, tf,
)


CAMERA = "agentview"
FIXTURE = "wooden_cabinet_1"
DRAWERS = ("top", "middle", "bottom")
OPEN = -0.145
MIN_PIXELS = 10  # ceil(0.05 * 14 * 14)
LOWER_PALM_DEPTH_M = .055


def world_pixels(sim, depth):
    rows, cols = np.indices(depth.shape, dtype=float)
    intr = get_camera_intrinsic_matrix(sim, CAMERA, *depth.shape)
    camera_to_world = get_camera_extrinsic_matrix(sim, CAMERA)
    z = get_real_depth_map(sim, depth)
    camera = np.stack(((cols + .5 - intr[0, 2]) * z / intr[0, 0],
                       (depth.shape[0] - rows - .5 - intr[1, 2]) * z / intr[1, 1], z), axis=-1)
    return camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def patch_coverage(mask):
    return mask.reshape(GRID, PATCH, GRID, PATCH).sum(axis=(1, 3)).reshape(-1)


def stage_drawers(env, base_state, opened=None):
    env.set_state(base_state)
    for part in DRAWERS:
        env.sim.data.set_joint_qpos(f"{FIXTURE}_{part}_level", OPEN if part == opened else 0.0)
    env.sim.forward()
    return env.env._get_observations(force_update=True)


def cabinet_regions(sim, raw_ids, world, cabinet_ids):
    model = sim.model
    owner = np.asarray(model.geom_bodyid)
    geom_names = [model.geom_id2name(i) or "" for i in range(model.ngeom)]

    masks = {"whole_cabinet": np.isin(raw_ids, cabinet_ids)}
    top_site = model.site_name2id(f"{FIXTURE}_top_side")
    site_pos = sim.data.site_xpos[top_site]
    site_rot = sim.data.site_xmat[top_site].reshape(3, 3)
    top_local = (world - site_pos) @ site_rot
    base_id = model.body_name2id(f"{FIXTURE}_base")
    masks["cabinet_top_surface"] = np.isin(raw_ids, np.flatnonzero(owner == base_id)) & (
        np.abs(top_local[..., 2]) <= .004
    )

    for part in DRAWERS:
        body = model.body_name2id(f"{FIXTURE}_cabinet_{part}")
        part_ids = [idx for idx in np.flatnonzero(owner == body) if model.geom_group[idx] == 1]
        handle_ids = [idx for idx in part_ids if "handle" in geom_names[idx]]
        if not handle_ids and len(part_ids) == 2:
            # The asset lists the drawer mesh first and its metal handle second.
            handle_ids = part_ids[1:]
        if len(part_ids) != 2 or len(handle_ids) != 1:
            raise RuntimeError(f"Unexpected drawer geometry for {part}: {part_ids}, {handle_ids}")
        handle = np.isin(raw_ids, handle_ids)
        moving_part = np.isin(raw_ids, part_ids)
        local = (world - sim.data.body_xpos[body]) @ sim.data.body_xmat[body].reshape(3, 3)
        # The cabinet asset defines the front panel near local y = -0.075 m.
        front_panel = moving_part & (local[..., 1] < -.065)
        masks[f"{part}_drawer"] = moving_part
        masks[f"{part}_front_and_handle"] = front_panel | handle

    masks["drawer_fronts"] = np.logical_or.reduce([masks[f"{part}_front_and_handle"] for part in DRAWERS])
    return masks


def gripper_regions(sim, raw_ids, world):
    model = sim.model
    owner = np.asarray(model.geom_bodyid)
    body_names = [model.body_id2name(i) or "" for i in range(model.nbody)]
    jaw_bodies = [i for i, name in enumerate(body_names)
                  if name.startswith("gripper0_") and ("finger" in name or "pad" in name)]
    if not jaw_bodies:
        raise RuntimeError("Could not resolve the moving gripper jaws")
    palm = model.body_name2id("gripper0_right_gripper")
    jaw_ids = np.flatnonzero(np.isin(owner, jaw_bodies))
    palm_ids = np.flatnonzero(owner == palm)
    tip_bodies = [i for i in jaw_bodies if body_names[i].endswith("_tip")]
    if not tip_bodies:
        raise RuntimeError("Could not resolve the gripper tip axis")
    palm_origin = sim.data.body_xpos[palm]
    palm_to_tips = sim.data.body_xpos[tip_bodies].mean(axis=0) - palm_origin
    tip_distance = np.linalg.norm(palm_to_tips)
    palm_depth = (world - palm_origin) @ (palm_to_tips / tip_distance)
    palm_visible = np.isin(raw_ids, palm_ids)
    masks = {}
    masks["gripper_tips"] = np.isin(raw_ids, jaw_ids)
    masks["gripper_palm_and_jaws"] = masks["gripper_tips"] | palm_visible
    lower_palm = palm_visible & (palm_depth >= LOWER_PALM_DEPTH_M) & (palm_depth <= tip_distance)
    masks["gripper_lower_palm_and_jaws"] = masks["gripper_tips"] | lower_palm

    details = {"gripper_jaw_bodies": [body_names[i] for i in jaw_bodies],
               "gripper_palm_body": body_names[palm], "lower_palm_start_from_origin_m": LOWER_PALM_DEPTH_M}
    return masks, details


def capture(env, obs):
    sim = env.sim
    raw_ids = obs[f"{CAMERA}_segmentation_element"][..., 0]
    _, depth = sim.render(SOURCE_SIZE, SOURCE_SIZE, camera_name=CAMERA, depth=True)
    world = world_pixels(sim, depth)
    cabinet_ids = env.env.model.instances_to_ids[FIXTURE]["geom"]
    masks = cabinet_regions(sim, raw_ids, world, cabinet_ids)
    gripper, details = gripper_regions(sim, raw_ids, world)
    masks.update(gripper)
    for key, mask in masks.items():
        masks[key] = prepare_geom_ids(mask.astype(np.int32)).astype(bool)
    return prepare_rgb(obs[f"{CAMERA}_image"]), masks, details


def write_panel(output, slug, title, image, mask):
    coverage = patch_coverage(mask)
    patches = np.flatnonzero(coverage >= MIN_PIXELS)
    if not len(patches):
        raise RuntimeError(f"No visible patch labels for {slug} ({int(mask.sum())} pixels)")
    canvas = Image.new("RGB", (472, 524), "#151c24")
    painter = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    small_font = ImageFont.truetype("DejaVuSans.ttf", 14)
    painter.text((12, 9), title, font=title_font, fill="#f3f5f8")
    painter.text((12, 36), f"Goal task 3 · Init 0 · Agent view · {len(patches)} GT patches",
                 font=small_font, fill="#b9c7d6")
    canvas.paste(overlay(image, mask, patches).resize((448, 448), Image.Resampling.NEAREST), (12, 58))
    painter.text((12, 507), "Teal: oracle patches    Yellow: visible mask outline",
                 font=small_font, fill="#e3ecf3")
    canvas.save(output / f"{slug}.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / "pixel_masks" / f"{slug}.png")
    return canvas, {"title": title, "patch_ids": patches.tolist(), "pixel_count": int(mask.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    original_torch_load = torch.load
    torch.load = lambda *a, **kwargs: original_torch_load(*a, **({"weights_only": False} | kwargs))

    task_id = 3
    bench = benchmark.get_benchmark_dict()["libero_goal"]()
    task = bench.get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), hard_reset=False, camera_heights=SOURCE_SIZE,
                             camera_widths=SOURCE_SIZE, camera_segmentations="element", render_gpu_device_id=args.gpu)
    try:
        env.seed(0)
        env.reset()
        env.set_init_state(bench.get_task_init_states(task_id)[0])
        settle(env, steps=10)
        base = env.get_sim_state()
        closed = capture(env, stage_drawers(env, base))
        opened_top = capture(env, stage_drawers(env, base, "top"))
        opened_middle = capture(env, stage_drawers(env, base, "middle"))
    finally:
        env.close()

    panels = (
        ("drawer_fronts_closed", "All three drawer fronts and handles", closed, "drawer_fronts"),
        ("top_drawer_front_handle", "Top drawer front and handle", closed, "top_front_and_handle"),
        ("cabinet_top_surface", "Cabinet top surface", closed, "cabinet_top_surface"),
        ("top_drawer_closed", "Top drawer closed", closed, "top_drawer"),
        ("top_drawer_open", "Top drawer open", opened_top, "top_drawer"),
        ("gripper_lower_palm_and_jaws", "Gripper jaws and lower palm", closed, "gripper_lower_palm_and_jaws"),
        ("middle_drawer_closed", "Middle drawer closed", closed, "middle_drawer"),
        ("middle_drawer_open", "Middle drawer open", opened_middle, "middle_drawer"),
        ("whole_cabinet", "Whole cabinet for comparison", closed, "whole_cabinet"),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pixel_masks").mkdir(exist_ok=True)
    thumbnails = Image.new("RGB", (1416, 1572), "#151c24")
    records = {}
    for i, (slug, title, (rgb, masks, _), key) in enumerate(panels):
        canvas, records[slug] = write_panel(args.output, slug, title, rgb, masks[key])
        thumbnails.paste(canvas, (i % 3 * 472, i // 3 * 524))
    thumbnails.save(args.output / "agent_patch_gt.png")
    rgb, masks, _ = closed
    jaws, records["gripper_tips"] = write_panel(
        args.output, "gripper_tips", "Gripper jaws only", rgb, masks["gripper_tips"],
    )
    _, records["gripper_palm_and_jaws"] = write_panel(
        args.output, "gripper_palm_and_jaws", "Gripper palm and jaws", rgb, masks["gripper_palm_and_jaws"],
    )
    comparison = Image.new("RGB", (944, 524), "#151c24")
    comparison.paste(jaws, (0, 0))
    with Image.open(args.output / "gripper_lower_palm_and_jaws.png") as expanded:
        comparison.paste(expanded, (472, 0))
    comparison.save(args.output / "gripper_comparison.png")
    payload = {"suite": "libero_goal", "task_id": task_id, "init_id": 0, "instruction": task.language,
               "open_joint_position_m": OPEN, "closed_joint_position_m": 0.0,
               "min_pixels_per_patch": MIN_PIXELS, "grid": [GRID, GRID], "preview": records,
               **closed[2]}
    (args.output / "patch_gt.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
