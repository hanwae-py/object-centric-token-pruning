#!/usr/bin/env python3
"""Render and label rearranged LIBERO scenes for detector dataset review."""

import argparse
import itertools
import json
import os
from pathlib import Path
from threading import RLock

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv as LiberoOffScreenRenderEnv
from robosuite import macros


SUITES = ("spatial", "object", "goal")
CAMERAS = {"agent": "agentview", "wrist": "robot0_eye_in_hand"}
SOURCE_SIZE, IMAGE_SIZE, GRID = 256, 224, 16
PATCH = IMAGE_SIZE // GRID
SUPPORT_NAMES = {"table_collision", "floor", "floor_collision"}
CROP_OFFSET = (1 - np.sqrt(0.9)) / 2
CROP = [[CROP_OFFSET] * 2 + [1 - CROP_OFFSET] * 2]
MIN_LAYOUT_DISTANCE_M = 0.08


class LayoutSamplingError(RuntimeError):
    """A reset did not yield an accepted layout."""


class OffScreenRenderEnv(LiberoOffScreenRenderEnv):
    """Preserve the RGB render and disable multisampling only for geometry IDs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._label_render_lock = RLock()
        self._label_context = None
        self._label_sim = None
        self._rgb_render = None
        self._clean_labels = bool(kwargs.get("camera_segmentations"))
        if self._clean_labels:
            self._install_label_renderer()

    def _install_label_renderer(self):
        sim = self.sim
        self._label_sim = sim
        self._rgb_render = sim.render
        original_render = sim.render

        def render(width=None, height=None, *, segmentation=False, **kwargs):
            with self._label_render_lock:
                if not segmentation:
                    return original_render(width, height, segmentation=False, **kwargs)
                context = sim._render_context_offscreen
                context.gl_ctx.make_current()
                rgb_context = context.con
                quality = sim.model._model.vis.quality
                old_samples = quality.offsamples
                quality.offsamples = 0
                try:
                    if self._label_context is None:
                        self._label_context = mujoco.MjrContext(
                            sim.model._model, mujoco.mjtFontScale.mjFONTSCALE_150
                        )
                    context.con = self._label_context
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context.con)
                    return original_render(width, height, segmentation=True, **kwargs)
                finally:
                    if context.con is not rgb_context:
                        self._label_context = context.con
                    context.con = rgb_context
                    quality.offsamples = old_samples
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, rgb_context)

        sim.render = render

    def _remove_label_renderer(self):
        with self._label_render_lock:
            if self._label_context is not None:
                self._label_sim._render_context_offscreen.gl_ctx.make_current()
                self._label_context.free()
                self._label_context = None
            if self._label_sim is not None:
                self._label_sim.render = self._rgb_render
                self._label_sim = None
                self._rgb_render = None

    def reset(self):
        replace_sim = self._clean_labels and self.env.hard_reset
        if replace_sim:
            self._remove_label_renderer()
        obs = super().reset()
        if replace_sim:
            self._install_label_renderer()
            obs = self.env._get_observations(force_update=True)
        return obs

    def close(self):
        self._remove_label_renderer()
        super().close()


def settle(env, steps=18):
    # Hold the robot with its normal controller while the free objects settle.
    for _ in range(steps):
        observation, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    return observation


def support_contacts(sim, geom_owner):
    supports = set()
    for index in range(sim.data.ncon):
        contact = sim.data.contact[index]
        for a, b in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
            if a in geom_owner and sim.model.geom_id2name(b) in SUPPORT_NAMES:
                supports.add(geom_owner[a])
    return supports


def rearrange(env, seed, priority_instance, keep_visible=(), previous_positions=(), *,
              prefer_translations=False):
    """Move distinct objects between existing or clear support positions."""
    rng = np.random.default_rng(seed)
    sim = env.sim
    model = env.env.model
    instance_geometry = model.instances_to_ids if keep_visible else {}
    parsed = env.env.parsed_problem
    classes = {name: category for category in parsed["objects"]
               for name in parsed["objects"][category]}
    for reset_index in range(4):
        env.seed(seed + reset_index)
        env.reset()
        settle(env, steps=26)
        original_state = sim.get_state().flatten()
        owners = model.geom_ids_to_instances
        supported = support_contacts(sim, owners)
        joints = {name: obj.joints[-1] for name, obj in env.env.objects_dict.items()
                  if obj.joints and np.shape(sim.data.get_joint_qpos(obj.joints[-1])) == (7,)}
        poses = {name: sim.data.get_joint_qpos(joint).copy() for name, joint in joints.items()}
        pairs = [pair for pair in itertools.combinations(sorted(supported & joints.keys()), 2)
                 if classes[pair[0]] != classes[pair[1]]
                 and np.linalg.norm(poses[pair[0]][:2] - poses[pair[1]][:2]) >= 0.12]
        rng.shuffle(pairs)
        pairs.sort(key=lambda pair: priority_instance not in pair)
        candidates = [{name: poses[other][:2] for name, other in (pair, pair[::-1])} for pair in pairs]
        # A bowl may start inside a drawer or on another object. Give it a
        # chance to move onto an empty part of the workspace as well.
        center = np.median([pose[:2] for pose in poses.values()], axis=0)
        clear_sites = center + rng.uniform(-0.25, 0.25, size=(48, 2))
        names = sorted(joints, key=lambda name: (name != priority_instance, name))
        translations = []
        for name in names:
            sites = [xy for xy in clear_sites
                     if np.linalg.norm(xy - poses[name][:2]) >= 0.14
                     and all(np.linalg.norm(xy - pose[:2]) >= 0.12
                             for other, pose in poses.items() if other != name)]
            translations.extend({name: xy} for xy in sites[:4])
        if prefer_translations or (priority_instance and not any(priority_instance in move for move in candidates)):
            candidates = translations + candidates
        else:
            candidates.extend(translations)
        floor = env.env.workspace_name == "floor"
        surface_z = 0.0 if floor else float(env.env.table_offset[2])
        for move in candidates:
            sim.set_state_from_flattened(original_state)
            for name, xy in move.items():
                pose = poses[name].copy()
                pose[:2] = xy
                if name not in supported:
                    pose[2] = surface_z + 0.10
                sim.data.set_joint_qpos(joints[name], pose)
                sim.data.set_joint_qvel(joints[name], np.zeros(6))
            sim.forward()
            observation = settle(env)
            final = {name: sim.data.get_joint_qpos(joint).copy() for name, joint in joints.items()}
            if not move.keys() <= support_contacts(sim, owners):
                continue
            if any(np.linalg.norm(final[name][:2] - xy) > 0.035
                   or np.linalg.norm(final[name][:2] - poses[name][:2]) < 0.10
                   for name, xy in move.items()):
                continue
            if any(np.linalg.norm(final[name][:3] - poses[name][:3]) > 0.03
                   for name in joints.keys() - move.keys()):
                continue
            if any(np.linalg.norm(sim.data.get_joint_qvel(joints[name])[:3]) > 0.07 for name in move):
                continue
            if any(not any(np.linalg.norm(final[name][:2] - previous[name][:2]) >= MIN_LAYOUT_DISTANCE_M
                           for name in final) for previous in previous_positions):
                continue
            if keep_visible and not visible_in_both_views(
                observation, set(keep_visible) | move.keys(), instance_geometry
            ):
                continue
            moved = {
                name: {"before_xyz_m": poses[name][:3].tolist(),
                       "after_xyz_m": final[name][:3].tolist(),
                       "xy_shift_m": float(np.linalg.norm(final[name][:2] - poses[name][:2]))}
                for name in move
            }
            positions = {name: pose[:3].tolist() for name, pose in final.items()}
            return seed + reset_index, observation, moved, positions
    raise LayoutSamplingError(f"Couldn't find a stable rearrangement for seed {seed}")


def crop(image, method):
    return tf.image.crop_and_resize(image[None], CROP, [0], (IMAGE_SIZE, IMAGE_SIZE), method=method)[0]


def prepare_rgb(rgb):
    rgb = tf.io.decode_jpeg(tf.image.encode_jpeg(rgb[::-1, ::-1]), channels=3)
    rgb = tf.image.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), method="lanczos3", antialias=True)
    rgb = tf.cast(tf.clip_by_value(tf.round(rgb), 0, 255), tf.uint8)
    rgb = crop(tf.image.convert_image_dtype(rgb, tf.float32), "bilinear")
    return tf.image.convert_image_dtype(rgb, tf.uint8, saturate=True).numpy()


def prepare_geom_ids(ids):
    ids = tf.image.resize(ids[::-1, ::-1, None], (IMAGE_SIZE, IMAGE_SIZE), method="nearest")
    return crop(ids, "nearest").numpy()[..., 0].astype(np.int32)


def visible_in_both_views(observation, instance_names, instance_geometry):
    for camera in CAMERAS.values():
        ids = prepare_geom_ids(observation[f"{camera}_segmentation_element"][..., 0])
        for name in instance_names:
            mask = np.isin(ids, instance_geometry[name]["geom"])
            if mask.sum() <= 60 or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
                return False
    return True


def objects(env):
    instance_map = env.env.model.instances_to_ids
    labels = {}
    for section in ("objects", "fixtures"):
        for category, names in env.env.parsed_problem[section].items():
            for name in names:
                if name in instance_map:
                    labels[name] = (category, instance_map[name]["geom"])
    gripper_ids = [i for i in range(env.sim.model.ngeom)
                   if "gripper" in (env.sim.model.geom_id2name(i) or "").lower()]
    if not gripper_ids:
        raise RuntimeError("No gripper geometry IDs found")
    labels["robot_gripper"] = ("gripper", gripper_ids)
    return labels


def overlay(rgb, mask, patches):
    base = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", base.size)
    draw = ImageDraw.Draw(layer)
    for patch_id in patches:
        row, col = divmod(patch_id, GRID)
        x, y = col * PATCH, row * PATCH
        draw.rectangle((x, y, x + PATCH - 1, y + PATCH - 1),
                       fill=(0, 220, 175, 95), outline=(35, 255, 210, 220))
    for cell in range(1, GRID):
        p = cell * PATCH
        draw.line((p, 0, p, IMAGE_SIZE - 1), fill=(255, 255, 255, 52))
        draw.line((0, p, IMAGE_SIZE - 1, p), fill=(255, 255, 255, 52))
    base = Image.alpha_composite(base, layer)
    # Yellow follows the visible silhouette inside the highlighted grid cells.
    padded = np.pad(mask, 1)
    interior = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                & padded[1:-1, :-2] & padded[1:-1, 2:])
    boundary = mask & ~interior
    result = np.asarray(base.convert("RGB")).copy()
    result[boundary] = (255, 221, 73)
    return Image.fromarray(result)


def export_view(output, scene_id, view, observation, labels):
    camera = CAMERAS[view]
    rgb = prepare_rgb(observation[f"{camera}_image"])
    ids = prepare_geom_ids(observation[f"{camera}_segmentation_element"][..., 0])
    scene_dir = output / scene_id / view
    scene_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(scene_dir / "rgb.png")
    view_record = {"rgb": f"{scene_id}/{view}/rgb.png", "instances": {}}
    for name, (category, geom_ids) in labels.items():
        mask = np.isin(ids, geom_ids)
        counts = mask.reshape(GRID, PATCH, GRID, PATCH).sum(axis=(1, 3)).ravel()
        patches = np.flatnonzero(counts).tolist()
        record = {"class": category, "visible_pixels": int(mask.sum()),
                  "patch_ids": patches, "pixel_counts": counts[patches].tolist(),
                  "mask": None, "overlay": None}
        if patches:
            Image.fromarray(mask.astype(np.uint8) * 255).save(scene_dir / f"{name}_mask.png")
            overlay(rgb, mask, patches).save(scene_dir / f"{name}_overlay.png")
            record["mask"] = f"{scene_id}/{view}/{name}_mask.png"
            record["overlay"] = f"{scene_id}/{view}/{name}_overlay.png"
        view_record["instances"][name] = record
    return view_record


def render_scene(output, suite, task_id, task, seed, gpu, keep_visible=(), *,
                 layout_id=None, previous_positions=()):
    scene_id = f"{suite}_{task_id:02d}"
    if layout_id is not None:
        scene_id += f"_layout{layout_id:02d}"
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), hard_reset=False,
                             camera_heights=SOURCE_SIZE, camera_widths=SOURCE_SIZE,
                             camera_segmentations="element", render_gpu_device_id=gpu)
    try:
        object_hints = list(env.obj_of_interest)
        used_seed, observation, moved, positions = rearrange(
            env, seed, next(iter(object_hints), None), keep_visible, previous_positions
        )
        labels = objects(env)
        actual_geom_ids = [geom for name, (_, ids) in labels.items() if name != "robot_gripper" for geom in ids]
        for camera in CAMERAS.values():
            segmentation = prepare_geom_ids(observation[f"{camera}_segmentation_element"][..., 0])
            if not np.isin(segmentation, actual_geom_ids).any():
                raise LayoutSamplingError(f"No labeled objects in the {camera} camera for {scene_id}")
        views = {view: export_view(output, scene_id, view, observation, labels) for view in CAMERAS}
        return {"id": scene_id, "suite": suite, "task_id": task_id, "layout_id": layout_id,
                "source_task_instruction": task.language, "source_bddl": task.bddl_file,
                "reset_seed": used_seed, "moved_instances": moved,
                "movable_positions_m": positions, "task_hint_instances": object_hints, "views": views}
    finally:
        env.close()


def write_gallery(output, scenes):
    options = "".join(f'<option value="{i}">{s["id"]}</option>' for i, s in enumerate(scenes))
    records = json.dumps(scenes).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LIBERO detector pilot</title>
<style>
body { max-width: 960px; margin: 38px auto; padding: 0 20px; font: 16px system-ui; color: #17202a; background: #f4f6f8 }
h1 { margin-bottom: 4px } label { display: inline-block; margin: 0 20px 12px 0 }
select { font: inherit; padding: 6px; margin-left: 5px; max-width: 90vw }
main { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px }
article { padding: 14px; background: white; border: 1px solid #d5dde4; border-radius: 8px }
h2 { margin: 0 0 8px } img { display: block; width: 100%; height: auto; image-rendering: pixelated }
aside { min-height: 2em; margin: 8px 0 } a { color: #145585 }
</style>
<h1>LIBERO detector pilot</h1>
<p>Choose a scene and an instance. Teal shows labeled patches. Yellow traces visible object pixels.</p>
<label>Scene <select id="scene">OPTIONS</select></label>
<label>Object instance <select id="obj"></select></label>
<p id="moved"></p>
<main>
<article><h2>Agent view</h2><img id="agent" alt="Agent view"><aside id="agent-info"></aside><a id="agent-rgb">RGB</a> · <a id="agent-mask">Mask PNG</a></article>
<article><h2>Wrist view</h2><img id="wrist" alt="Wrist view"><aside id="wrist-info"></aside><a id="wrist-rgb">RGB</a> · <a id="wrist-mask">Mask PNG</a></article>
</main>
<p><a href="manifest.json">Dataset manifest and patch IDs</a></p>
<script>
const records = RECORDS;
const scene = document.querySelector('#scene');
const obj = document.querySelector('#obj');
function render() {
  const sample = records[scene.value];
  for (const view of ['agent', 'wrist']) {
    const record = sample.views[view];
    const label = record.instances[obj.value];
    document.getElementById(view).src = label.overlay || record.rgb;
    document.getElementById(`${view}-rgb`).href = record.rgb;
    const mask = document.getElementById(`${view}-mask`);
    mask.hidden = !label.mask;
    if (label.mask) mask.href = label.mask;
    document.getElementById(`${view}-info`).textContent = label.overlay
      ? `${label.patch_ids.length} patches · ${label.visible_pixels} visible pixels`
      : 'Instance not visible in this view';
  }
}
function chooseScene() {
  const sample = records[scene.value];
  const names = Object.keys(sample.views.agent.instances);
  obj.replaceChildren(...names.map(name => new Option(name.replaceAll('_', ' '), name)));
  obj.value = sample.task_hint_instances.find(name => names.includes(name)) || Object.keys(sample.moved_instances)[0];
  document.querySelector('#moved').textContent = 'Moved: ' + Object.entries(sample.moved_instances)
    .map(([name, change]) => `${name.replaceAll('_', ' ')} (${Math.round(100 * change.xy_shift_m)} cm)`).join(', ');
  render();
}
scene.addEventListener('change', chooseScene);
obj.addEventListener('change', render);
chooseScene();
</script></html>
"""
    (output / "index.html").write_text(page.replace("OPTIONS", options).replace("RECORDS", records))


def write_review(output, scenes):
    lines = ["# LIBERO detector pilot", "", "Use the [gallery](index.html) to inspect both views by object instance.",
             "Open the PNG links below for a side-by-side starting point in Markdown.", "",
             "| Scene | Example instance | Agent | Wrist |", "| --- | --- | --- | --- |"]
    for scene in scenes:
        by_name = scene["views"]["agent"]["instances"]
        preferred = [*scene["task_hint_instances"], *scene["moved_instances"], *by_name]
        name = next(k for k in preferred if k in by_name and by_name[k]["overlay"])
        links = []
        for view in CAMERAS:
            path = scene["views"][view]["instances"][name]["overlay"]
            links.append(f"[Overlay]({path})" if path else f"[RGB only]({scene['views'][view]['rgb']})")
        lines.append(f"| {scene['id']} | `{name}` | {links[0]} | {links[1]} |")
    lines.extend(["", "[Manifest with class names, masks, and patch IDs](manifest.json)", ""])
    (output / "REVIEW.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, default=10651)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--layouts-per-task", type=int, default=1)
    parser.add_argument("--keep-visible", nargs="+", default=(),
                        help="require these instances and moved objects to fit in both views")
    args = parser.parse_args()
    if args.layouts_per_task < 1:
        parser.error("--layouts-per-task must be at least 1")
    tf.config.set_visible_devices([], "GPU")
    if macros.IMAGE_CONVENTION != "opengl":
        raise RuntimeError("This exporter expects the original OpenGL camera convention")
    args.output.mkdir(parents=True, exist_ok=False)
    scenes = []
    task_stride = max(100, 20 * args.layouts_per_task)
    suite_stride = max(10000, 10 * task_stride)
    for index, suite in enumerate(SUITES):
        if suite not in args.suites:
            continue
        suite_def = benchmark.get_benchmark_dict()[f"libero_{suite}"]()
        for task_id in args.task_ids:
            previous_positions = []
            for layout in range(args.layouts_per_task):
                seed = args.seed + suite_stride * index + task_stride * task_id + layout * 20
                layout_id = layout if args.layouts_per_task > 1 else None
                attempts = (0, 4, 8, 12, 16) if layout_id is not None else (0,)
                for offset in attempts:
                    try:
                        sample = render_scene(
                            args.output, suite, task_id, suite_def.get_task(task_id), seed + offset,
                            args.render_gpu, args.keep_visible, layout_id=layout_id,
                            previous_positions=previous_positions,
                        )
                    except LayoutSamplingError as error:
                        print(error, flush=True)
                    else:
                        break
                else:
                    raise LayoutSamplingError(f"No accepted layout for {suite} task {task_id}, layout {layout}")
                previous_positions.append(sample["movable_positions_m"])
                scenes.append(sample)
                print(sample["id"], [(name, round(move["xy_shift_m"], 3))
                                      for name, move in sample["moved_instances"].items()], flush=True)
    split = "detector_training_pilot" if args.layouts_per_task == 1 else "detector_training_layouts"
    manifest = {"version": 1, "split": split, "official_inits_used": False,
                "layouts_per_task": args.layouts_per_task,
                "image_size": IMAGE_SIZE, "patch_grid": GRID, "patch_id_rule": "row * 16 + column",
                "patch_inclusion": "any visible instance pixel in the policy-aligned grid cell",
                "source_instruction_usage": "template provenance only; rearrangement may change spatial relations",
                "scenes": scenes}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_gallery(args.output, scenes)
    write_review(args.output, scenes)


if __name__ == "__main__":
    main()
