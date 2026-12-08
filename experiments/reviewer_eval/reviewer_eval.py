#!/usr/bin/env python3
"""Matched reviewer controls, hybrid mask audit, and one-encoding latency."""

import argparse
import ast
from contextlib import redirect_stderr
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path
import sys
import time
from typing import Optional
from unittest.mock import patch

ROOT = Path(os.environ.get("OFT_BASE", "/workspace/openvla_oft"))
os.environ["OFT_BASE"] = str(ROOT)
sys.path.insert(0, str(ROOT / "pruning/eval"))
import sr_mlp_variants_50t as M
import sr_speed_wrist_v23 as V
import numpy as np
import torch
from libero.libero import get_libero_path
from generate import Oracle, OffScreenRenderEnv
from gt_oracle import obj_body_names, parse_obj_of_interest, hand_route_score
from model import GoalPriorityMLP
from prune_forward import build_inputs, predict_action_pruned
from selector import HEADS, select


AGENT_ONLY = {"agent_only_adp", "agent_only_ours", "shared_agent_adp", "shared_agent_ours"}
COMPONENTS = {"hand", "target", "goal", "without_route", "full"}
SIMPLE = {"random", "center", "objects"}
ADP = {"agent_only_adp", "shared_agent_adp", "latency_adp"}
METHODS = AGENT_ONLY | COMPONENTS | SIMPLE | {"scorer_audit", "latency"}
FULL = np.ones(512, dtype=bool)
SCOPE = M.SUITES.keys() & {"spatial", "object", "goal"}


def released_adp_functions():
    source = ROOT / "adp_ckpt_goal/modeling_prismatic.py"
    tree = ast.parse(source.read_text())
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OpenVLAForActionPrediction")
    names = {"_compute_qk_importance_generic", "predict_action"}
    functions = [node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    env = {"torch": torch, "np": np, "Optional": Optional, "PreTrainedModel": torch.nn.Module,
           "IGNORE_INDEX": M.IGNORE_INDEX}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), env)
    return env["_compute_qk_importance_generic"], env["predict_action"]


ADP_IMPORTANCE, RELEASED_PREDICT = released_adp_functions()


def top_np(scores, count):
    mask = np.zeros(256, dtype=bool)
    mask[np.argsort(-np.asarray(scores), kind="stable")[:count]] = True
    return mask


def adp_mask(vla, lang, patches, split):
    scores = ADP_IMPORTANCE(vla.language_model, lang, patches, 0)
    picked = [torch.topk(scores[256*i:256*(i+1)], k=k, largest=True, sorted=False).indices + 256*i
              for i, k in enumerate(split)]
    return torch.sort(torch.cat(picked)).values.to(patches.device)


def spatial_groups(env, cfg, target, goal):
    hand = V.cover(cfg, env.sim, V.HAND_BODIES, "agentview")
    t = V.cover(cfg, env.sim, [target], "agentview")
    g = V.cover(cfg, env.sim, [goal], "agentview")
    return dict(hand=hand.reshape(-1), target=t.reshape(-1), goal=g.reshape(-1),
                route=V.route_patches([hand, t, g]).reshape(-1))


def ratio(a, b):
    return float(a / b) if b else None


class Model:
    def __init__(self, suite, checkpoint, goal_checkpoint):
        self.suite = suite
        self.cfg, self.vla, self.processor, self.head, self.projector = M.load_oft(M.build_cfg(suite, checkpoint=checkpoint))
        self.cfg.unnorm_key = M.SUITES[suite][1]
        original = torch.load(M.AGENT_MLP_PT, map_location="cuda")
        wrist = torch.load(M.WRIST_MLP_PT, map_location="cuda")
        self.agent = M.PruneMLP(original["in_dim"], original["hidden"]).cuda().eval()
        self.wrist = M.PruneMLP(wrist["in_dim"], wrist["hidden"]).cuda().eval()
        self.agent.load_state_dict(original["state_dict"])
        self.wrist.load_state_dict(wrist["state_dict"])
        if suite == "goal":
            trained = torch.load(goal_checkpoint, map_location="cuda")
            if tuple(trained["heads"]) != HEADS:
                raise ValueError("Expected the part-aware Goal checkpoint")
            self.goal_agent = GoalPriorityMLP(trained["in_dim"], trained["hidden"], heads=HEADS).cuda().eval()
            self.goal_agent.load_state_dict(trained["state_dict"])
            self.thresholds = trained["thresholds"]

    def learned_agent(self, embedding, count):
        if self.suite == "goal":
            p = self.goal_agent(embedding.float()).sigmoid().cpu().numpy()
            mask = select(p, self.thresholds)
            if count > 62:
                candidates = p >= np.asarray(self.thresholds)
                score = p[:, (0, 2, 3)].max(axis=1)
                capped_only = candidates[:, (1, 4)].any(axis=1) & ~candidates[:, (0, 2, 3)].any(axis=1)
                eligible = np.flatnonzero(~mask & ~capped_only)
                rank = np.argsort(-score[eligible], kind="stable")
                mask[eligible[rank[:count-int(mask.sum())]]] = True
            if int(mask.sum()) != count:
                raise RuntimeError(f"The Goal scorer kept {int(mask.sum())} agent patches, expected {count}")
            return mask
        return M.topk_mask(self.agent(embedding.float()), count)

    @torch.inference_mode()
    def forward(self, inputs, proprio, choose):
        vla = self.vla
        ids, attn = inputs["input_ids"], inputs["attention_mask"]
        if not torch.all(ids[:, -1] == M.EMPTY_TOKEN):
            ids = torch.cat((ids, ids.new_full((ids.shape[0], 1), M.EMPTY_TOKEN)), dim=1)
        labels = torch.full_like(ids, M.IGNORE_INDEX)
        prompt_len = ids.shape[-1] - 1
        ids, attn = vla._prepare_input_for_action_prediction(ids, attn)
        labels = vla._prepare_labels_for_action_prediction(labels, ids)
        embeddings = vla.get_input_embeddings()(ids)
        action_mask = vla._process_action_masks(labels)
        lang = embeddings[~action_mask].reshape(embeddings.shape[0], -1, embeddings.shape[2])
        patches = vla._process_vision_features(inputs["pixel_values"], lang, use_film=False)
        idx = choose(lang, patches)
        kept = idx.numel()
        patches = patches.index_select(1, idx)
        use_prop = proprio is not None and self.projector is not None
        if use_prop:
            prop = torch.as_tensor(proprio, device=patches.device, dtype=patches.dtype)
            patches = vla._process_proprio_features(patches, prop, self.projector)
        actions, _ = vla._regression_or_discrete_prediction(
            embeddings, action_mask, patches, attn, labels, kept + int(use_prop), prompt_len, self.head,
        )
        return vla._unnormalize_actions(actions, self.cfg.unnorm_key), idx

    def hybrid_idx(self, patches):
        agent = self.learned_agent(patches[0, :256], 62)
        agent = torch.as_tensor(agent, device=patches.device)
        wrist = M.topk_mask(self.wrist(patches[0, 256:].float()), 92)
        return torch.cat((agent, wrist)).nonzero().flatten()


def goal_labels(oracle):
    if oracle is None:
        return None
    labels, _ = oracle.labels()
    return labels.astype(bool)


def diagnostic(env, model, oracle, target, goal, mask):
    roles = goal_labels(oracle)
    bodies = obj_body_names([name for name in (target, goal) if name])
    expected = V.v3_mask(env, model.cfg, target, goal, bodies, 1).astype(bool)
    if roles is not None:
        expected[:256] = select(roles.astype(float), [.5] * len(HEADS))
        groups = dict(zip(HEADS, roles.T))
    else:
        groups = spatial_groups(env, model.cfg, target, goal)
    wrist_target, wrist_goal, _, _ = V._wrist_groups(env, model.cfg, target, goal)
    groups = {f"agent_{name}": region for name, region in groups.items()}
    groups.update(wrist_target=wrist_target.reshape(-1), wrist_goal=wrist_goal.reshape(-1))
    out = {}
    for side, view in (("agent", slice(0, 256)), ("wrist", slice(256, 512))):
        p, g = mask[view], expected[view]
        out[side + "_iou"] = ratio((p & g).sum(), (p | g).sum())
        out[side + "_agreement"] = float((p == g).mean())
    for name, truth in groups.items():
        selected = mask[:256] if name.startswith("agent_") else mask[256:]
        out[name + "_coverage"] = ratio((selected & truth).sum(), truth.sum())
    return out


def episode(model, env, task, names, init, method, seed):
    target, goal = names[0], names[-1] if len(names) > 1 else None
    need_goal_oracle = model.suite == "goal" and (method in COMPONENTS or method == "scorer_audit")
    oracle = Oracle(env, model.cfg, names, task.language) if need_goal_oracle else None
    rng = np.random.default_rng(seed)
    counts, metrics = [], []
    center_distance = -((np.indices((16, 16)) - 7.5)**2).sum(axis=0).reshape(-1)

    def predict(vla, inputs, amlp, wmlp, wthr, kind, active, proprio, pp, head, key):
        def choose(lang, patches):
            if not active:
                return torch.arange(512, device=patches.device)
            if method in ADP:
                return adp_mask(vla, lang, patches, (77, 256))
            if method in AGENT_ONLY:
                if method == "agent_only_ours":
                    agent = torch.as_tensor(model.learned_agent(patches[0, :256], 77), device=patches.device)
                else:
                    agent = M.topk_mask(model.agent(patches[0, :256].float()), 77)
                wrist = torch.ones(256, dtype=torch.bool, device=patches.device)
                return torch.cat((agent, wrist)).nonzero().flatten()
            if method == "scorer_audit":
                idx = model.hybrid_idx(patches)
                mask = FULL.copy()
                mask[:] = False
                mask[idx.cpu().numpy()] = True
                metrics.append(diagnostic(env, model, oracle, target, goal, mask))
                return idx
            wrist = M.topk_mask(model.wrist(patches[0, 256:].float()), 92).cpu().numpy()
            if method in COMPONENTS:
                roles = goal_labels(oracle)
                groups = dict(zip(HEADS, roles.T)) if roles is not None else spatial_groups(env, model.cfg, target, goal)
                if method in ("hand", "target", "goal"):
                    agent = groups[method]
                else:
                    agent = groups["hand"] | groups["target"] | groups["goal"]
                    if "closed_drawer_border" in groups:
                        agent = agent | groups["closed_drawer_border"]
                    if method == "full":
                        agent = agent | groups["route"]
            elif method == "center":
                agent, wrist = top_np(center_distance, 62), top_np(center_distance, 92)
            elif method == "objects":
                bodies = obj_body_names(names)
                keep = [top_np(hand_route_score(env.sim, bodies, model.cfg, camera=camera,
                                               flipx=True, objects_only=True), k)
                        for camera, k in (("agentview", 62), ("robot0_eye_in_hand", 92))]
                agent, wrist = keep
            else:
                agent, wrist = (top_np(rng.random(256), k) for k in (62, 92))
            return torch.as_tensor(np.flatnonzero(np.concatenate((agent, wrist))), device=patches.device)

        actions, idx = model.forward(inputs, proprio, choose)
        counts.append(int(idx.numel()))
        return actions, int(idx.numel())

    with patch.object(M, "predict_variant", predict), patch.object(
        M, "AdpGate", partial(M.AdpGate, limit_consecutive_pruned=True, max_consecutive_pruned=3),
    ):
        success, steps = M.run_episode(env, model.cfg, model.vla, model.processor, model.head, model.projector,
                                       None, None, None, "dual30_fixed", init, task.language,
                                       M.MAX_STEPS[model.suite], {"seconds": [], "tokens": []})
    return {"success": success, "steps": steps, "tokens": counts, "metrics": metrics}


def latency(model, bench):
    observations = []
    for task_id, init in ((0, 2), (3, 17), (7, 32)):
        task = bench.get_task(task_id)
        env, _ = M.get_libero_env(task, "openvla", resolution=256)
        try:
            env.reset()
            obs = env.set_init_state(bench.get_task_init_states(task_id)[init])
            for _ in range(10):
                obs, _, _, _ = env.step(M.get_libero_dummy_action("openvla"))
            observations.append((obs, task.language))
        finally:
            env.close()
    def call(name, sample):
        obs, instruction = sample
        inputs, proprio = build_inputs(model.cfg, model.vla, model.processor, M.build_step(obs), instruction)
        def choose(lang, patches):
            if name == "unpruned":
                return torch.arange(512, device=patches.device)
            if name == "adp":
                return adp_mask(model.vla, lang, patches, (62, 92))
            if name == "hybrid_full":
                if model.suite != "goal":
                    model.agent(patches[0, :256].float())
                    model.wrist(patches[0, 256:].float())
                return torch.arange(512, device=patches.device)
            return model.hybrid_idx(patches)
        return model.forward(inputs, proprio, choose)

    model.vla._compute_qk_importance_generic = ADP_IMPORTANCE
    keys = ("unpruned", "adp", "hybrid", "hybrid_full")
    for sample in observations:
        inputs, proprio = build_inputs(model.cfg, model.vla, model.processor, M.build_step(sample[0]), sample[1])
        with torch.inference_mode(), redirect_stderr(StringIO()):
            official, _ = RELEASED_PREDICT(model.vla, **inputs, unnorm_key=model.cfg.unnorm_key,
                                           proprio=proprio, proprio_projector=model.projector, action_head=model.head,
                                           qk_keep_config={"qk_keep_enabled": True, "qk_keep_ratio": .30,
                                                           "qk_keep_split": [.4, .6], "qk_layer": 0})
        official_idx = list(model.vla._last_keep_idx)
        for name in keys:
            with patch.object(model.vla, "_process_vision_features", wraps=model.vla._process_vision_features) as encoder:
                actions, idx = call(name, sample)
                assert encoder.call_count == 1 and idx.numel() == (512 if name in ("unpruned", "hybrid_full") else 154)
            if name == "adp":
                assert idx.cpu().tolist() == official_idx
                np.testing.assert_allclose(actions, official, rtol=1e-5, atol=1e-5)
            else:
                mask = np.zeros(512, bool)
                mask[idx.cpu().numpy()] = True
                reference, _ = predict_action_pruned(model.vla, inputs, mask, proprio, model.projector,
                                                      model.head, model.cfg.unnorm_key)
                np.testing.assert_allclose(actions, reference, rtol=1e-5, atol=1e-5)
    times = {key: [] for key in keys}
    for i in range(5):
        for name in keys[i % len(keys):] + keys[:i % len(keys)]:
            for sample in observations:
                call(name, sample)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for step in range(50):
                call(name, observations[step % 3])
            torch.cuda.synchronize()
            times[name].append(1000 * (time.perf_counter() - start) / 50)
    return {"times_ms": times, "one_encoding_verified": True, "released_adp_masks_verified": True,
            "reference_actions_verified": True, "calls_per_repetition": 50}


def save(path, data):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--suite", choices=sorted(SCOPE), required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--goal-agent", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    method, suite = args.method, args.suite
    tasks = [int(t) for t in args.tasks.split(",")]
    if method != "latency":
        tasks = [task for task in tasks if not (args.out / f"task_{task}.json").exists()]
        if not tasks:
            return
    checkpoint = M.COMBINED_CKPT if method.startswith("shared_") else M.SUITES[suite][0]
    model = Model(suite, checkpoint, args.goal_agent)
    bench = M.benchmark.get_benchmark_dict()[M.SUITE2NAME[suite]]()
    if method == "latency":
        save(args.out / "latency.json", {"suite": suite, "gpu": args.gpu, **latency(model, bench)})
        return
    for task_id in tasks:
        task = bench.get_task(task_id)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        names = parse_obj_of_interest(bddl)
        inits = bench.get_task_init_states(task_id)
        need_masks = suite == "goal" and (method in COMPONENTS or method == "scorer_audit")
        if need_masks:
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), hard_reset=False, camera_heights=256, camera_widths=256)
            env.seed(0)
            env.reset()
            env._install_label_renderer()
        else:
            env, _ = M.get_libero_env(task, "openvla", resolution=256)
        rows = []
        try:
            for init in range(1 if args.smoke else 50):
                record = episode(model, env, task, names, inits[init], method, 7 + task_id * 1000 + init)
                rows.append({"init_id": init, **record})
                if (init + 1) % 10 == 0:
                    print(f"{suite} task {task_id}: {init + 1}/50", flush=True)
        finally:
            env.close()
        save(args.out / f"task_{task_id}.json", {"method": method, "suite": suite, "gpu": args.gpu, "task_id": task_id,
                                               "checkpoint": checkpoint, "episodes": rows})


if __name__ == "__main__":
    main()
