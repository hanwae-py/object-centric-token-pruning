#!/usr/bin/env python3
"""Capture MP4s from the frozen uncapped Dual-30 evaluator."""

import argparse
import json
from pathlib import Path
import sys

from run_partition import REVISIONS, compile_evaluator


FPS = 20
TASK = 3
METHOD = "dual30_fixed"
HOOKS = {
    "for trial in range(args.trials):": "for trial in replay_inits(task_id):",
    "        step = build_step(obs)\n":
        "        step = build_step(obs)\n        capture.inference_input(step, steps)\n",
    "    keep = make_keep_mask(method, gate_state, a_scores, w_scores, wthr)\n":
        "    keep = make_keep_mask(method, gate_state, a_scores, w_scores, wthr)\n    capture.mask(keep)\n",
    '        meter["tokens"].append(kept)\n':
        '        meter["tokens"].append(kept)\n        if steps == 0:\n            capture.frame(obs, steps)\n',
    "            steps += 1\n":
        "            steps += 1\n            capture.frame(obs, steps)\n",
    "                ok, steps = run_episode(":
        '                capture.start(task_id, trial, len(meter["tokens"]))\n'
        "                ok, steps = run_episode(",
    "                step_counts.append(int(steps))":
        '                capture.finish(ok, steps, meter["tokens"])\n'
        "                step_counts.append(int(steps))",
}


def load_reference(path, suite="goal", task=TASK, gpu=3):
    source = json.loads(path.read_text())
    expected = {"method": METHOD, "suite": suite, "task_id": task, "gpu": gpu,
                "checkpoint_revision": REVISIONS[suite]}
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Reference does not match the original {suite} task {task} run on GPU {gpu}.")
    episodes = source["episodes"]
    if [episode["init_id"] for episode in episodes] != list(range(50)):
        raise ValueError("Expected reference outcomes for init IDs 0 through 49.")
    return episodes


class Capture:
    def __init__(self, output, reference, selected, suite="goal", task=TASK):
        import cv2
        import imageio.v2 as imageio
        import numpy as np

        cv2.setNumThreads(1)
        self.cv2 = cv2
        self.imageio = imageio
        self.np = np
        self.output = output
        self.reference = reference
        self.selected = selected
        self.suite = suite
        self.task = task
        self.writer = None

    def label(self, text, point, scale=0.56, color=(243, 245, 249)):
        self.cv2.putText(self.canvas, text, point, self.cv2.FONT_HERSHEY_SIMPLEX,
                         scale, color, 1, self.cv2.LINE_AA)

    def start(self, task, init, meter_start):
        if task != self.task or init not in self.selected:
            return
        self.init = init
        self.meter_start = meter_start
        if (self.output / f"init_{init:02d}.json").is_file():
            return  # Retrying the replay still advances the environment through earlier inits.
        self.path = self.output / f"init_{init:02d}.partial.mp4"
        self.writer = self.imageio.get_writer(
            self.path, fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
            output_params=["-preset", "ultrafast", "-crf", "19", "-threads", "1", "-movflags", "+faststart"],
        )
        self.frames = 0
        self.canvas = self.np.full((640, 544, 3), (19, 24, 32), dtype=self.np.uint8)
        self.label(f"{self.suite.title()} task {self.task}   |   Init {init:02d}", (12, 22), 0.66)
        self.label("Agent camera", (12, 48))
        self.label("Wrist camera", (276, 48))

    def inference_input(self, step, actions):
        if self.writer is not None:
            self.policy_images = (step["image"], step["wrist_image"])
            self.inference_action = actions

    def mask(self, keep):
        if self.writer is None:
            return
        kept = keep.detach().cpu().numpy().reshape(2, 16, 16)
        counts = [int(mask.sum()) for mask in kept]
        for image, mask, x in zip(self.policy_images, kept, (12, 276)):
            pane = self.cv2.resize(self.np.asarray(image), (256, 256), interpolation=self.cv2.INTER_LINEAR)
            dropped = (~mask).repeat(16, axis=0).repeat(16, axis=1)
            blue = self.np.array([54, 115, 212])
            pane[dropped] = (0.37 * pane[dropped] + 0.63 * blue).astype(self.np.uint8)
            pane[::16, :, :] = 193
            pane[:, ::16, :] = 193
            self.canvas[348:604, x:x + 256] = pane
        self.canvas[313:347] = (19, 24, 32)
        self.label(f"Inference at action {self.inference_action:03d}  |  {counts[0]} agent + {counts[1]} wrist kept",
                   (12, 335), 0.51)

    def frame(self, obs, steps):
        if self.writer is None:
            return
        self.canvas[55:311, 12:268] = obs["agentview_image"][::-1, ::-1]
        self.canvas[55:311, 276:532] = obs["robot0_eye_in_hand_image"][::-1, ::-1]
        self.canvas[608:] = (19, 24, 32)
        self.label(f"Action {steps:03d}   |   Blue = pruned patch", (12, 628), 0.52)
        self.writer.append_data(self.canvas)
        self.frames += 1

    def finish(self, success, steps, tokens):
        if self.writer is None:
            return
        if self.frames != steps + 1:
            raise RuntimeError(f"Expected a frame at every action in init {self.init}.")
        kept = tokens[self.meter_start:]
        original = self.reference[self.init]
        result = {"success": bool(success), "chunks": len(kept),
                  "tokens_removed": 512 * len(kept) - sum(map(int, kept))}
        matches = all(original[key] == value for key, value in result.items())
        outcome = "success" if success else "failure"
        name = f"{self.suite}_task{self.task:02d}_init_{self.init:02d}.mp4"
        self.canvas[608:] = (19, 24, 32)
        self.label(f"{outcome.upper()}   |   {steps} robot actions   |   Blue = pruned", (12, 628), 0.55,
                   (108, 235, 170) if success else (255, 151, 151))
        for _ in range(FPS):
            self.writer.append_data(self.canvas)
        self.writer.close()
        self.writer = None
        self.path.replace(self.output / name)
        record = {"init_id": self.init, "video": name, "original_success": original["success"],
                  "actions": steps, "matches_record": matches, "replay": result}
        target = self.output / f"init_{self.init:02d}.json"
        temporary = target.with_suffix(".next")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(target)
        print(f"Saved {name} ({steps} actions; matches run record: {matches})", flush=True)


def write_index(output, selected, suite="goal", task=TASK, gpu=3):
    records = [json.loads(path.read_text()) for path in sorted(output.glob("init_*.json"))]
    records = [row for row in records if row["init_id"] in selected and (output / row["video"]).is_file()]
    lines = [f"# {suite.title()} task {task} videos", "", f"**{len(records)}/{len(selected)} MP4s saved.**", "",
             f"Ours Dual-30 fixed on GPU {gpu},",
             "with 62 agent and 92 wrist tokens on pruned calls and an uncapped motion gate.",
             "Each MP4 shows the two live cameras above the policy's corresponding inference frames.",
             "Blue marks dropped patches. The lower panels update when the policy predicts a new action chunk.", "",
             "Selected init IDs: " + ", ".join(map(str, selected)) + ".", "",
             "| Init ID | Recorded outcome | Replay outcome | Actions | Matches run record¹ | MP4 |",
             "|---:|---|---|---:|---|---|"]
    for row in records:
        original = "Success" if row["original_success"] else "Failure"
        replay = "Success" if row["replay"]["success"] else "Failure"
        match = "Yes" if row["matches_record"] else "No"
        lines.append(f"| {row['init_id']} | {original} | {replay} | {row['actions']} | {match} | [Watch]({row['video']}) |")
    lines += ["", "¹ The source record contains success, chunk count, and total tokens removed."]
    temporary = output / "README.next"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "README.md")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--mode", choices=("index", "preflight", "capture"), default="capture")
    parser.add_argument("--original-order", action="store_true")
    parser.add_argument("--inits", nargs="+", type=int, default=list(range(50)))
    parser.add_argument("--suite", choices=REVISIONS, default="goal")
    parser.add_argument("--task", type=int, choices=range(10), default=TASK)
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()
    selected = sorted(set(args.inits))
    if not set(selected) <= set(range(50)):
        parser.error("Init IDs must be in 0–49.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "index":
        write_index(args.output, selected, args.suite, args.task, args.gpu)
        return
    reference = load_reference(args.reference, args.suite, args.task, args.gpu)
    path, code = compile_evaluator(METHOD, HOOKS)
    if args.mode == "preflight":
        import imageio_ffmpeg

        print(f"Evaluator verified. Encoder: {imageio_ffmpeg.get_ffmpeg_exe()}", flush=True)
        return
    tasks = range(args.task + 1) if args.original_order else (args.task,)

    def replay_inits(task):
        if not args.original_order:
            return selected
        return range(max(selected) + 1) if task == args.task else range(50)

    sys.argv = [str(path), "--methods", METHOD, "--suites", args.suite, "--trials", "50",
                "--tasks", str(len(tasks)), "--outdir", str(args.output),
                "--progress", str(args.output / "progress.md"), "--checkpoint-mode", "persuite",
                "--checkpoint", f"moojink/openvla-7b-oft-finetuned-libero-{args.suite}"]
    capture = Capture(args.output, reference, selected, args.suite, args.task)
    try:
        exec(code, {"__name__": "__main__", "__file__": str(path), "selected_tasks": tasks,
                    "replay_inits": replay_inits, "capture": capture, "record": lambda *args: None})
    finally:
        if capture.writer is not None:
            capture.writer.close()
    records = write_index(args.output, selected, args.suite, args.task, args.gpu)
    if len(records) != len(selected):
        raise RuntimeError(f"Saved {len(records)} of {len(selected)} expected MP4s")
    if not args.original_order and any(not row["matches_record"] for row in records):
        sys.exit(3)  # The launcher can replay the original task sequence if needed.


if __name__ == "__main__":
    main()
