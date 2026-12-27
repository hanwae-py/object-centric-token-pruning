# Object-Centric Spatial Token Pruning for Vision-Language-Action Models

Code, scorer weights and raw rollout results for the paper
*Object-Centric Spatial Token Pruning for Vision-Language-Action Models* (IEEE Access, under review).

The method prunes visual tokens inside OpenVLA-OFT on LIBERO. Spatial and Object use the base
agent- and wrist-view scorers. Goal uses a part-aware agent-view scorer and the base wrist scorer.
These scorers use the policy's patch embeddings. LIBERO-Long uses a sequential scorer for both
views that also uses the benchmark task index, its goal conditions, and robot proprioception.
A simulator teacher supplies the training labels. The motion gate from VLA-ADP decides which
policy calls are pruned.

## Repository layout

```
pruning/
  lib/            adp_gate.py (motion gate), prune_forward.py / adp_prune.py (pruned forward pass),
                  oft_infer.py (OpenVLA-OFT inference wrapper), gt_oracle.py (spatial teacher)
  mlp/            data generation and training of the base agent-view and wrist-view scorers
  eval/           rollout evaluators (sr_mlp_variants_50t.py and sr_speed_all.py are frozen, see below)
  bench/          latency micro-benchmark
  video/          keep-mask visualisation
  prune_mlp.pt    base agent-view scorer (2.24M parameters)
  wrist_mlp.pt    base wrist-view scorer
experiments/
  libero_final_5methods_20261201/   main matched comparison (Table 1) and its variants, shared checkpoint,
                                    LIBERO-Long controls, dynamic split, Dual-40, no-gate
  agent_part_mlp_20261201/          part-aware Goal scorer: data, model, training, checkpoint
  long_sequential_mlp_20261207/     task-conditioned sequential LIBERO-Long scorer and its ablations
  reviewer_eval/                    agent-only, component and role ablations, scorer audit, latency
  mlp_fixed_70_106_20261130/        task-to-GPU partition used by the runs
  preflight.sh                      hash check of all frozen files
analysis/
  task_bootstrap_ci.py              McNemar tests and task-level bootstrap CIs
  flops_speedup.py                  LLM-FLOPs speedup with VLA-ADP's complexity model
third_party/
  openvla_oft.patch, vla_adp.patch  our changes to the upstream repositories
  vla_adp_configs/                  VLA-ADP evaluation configs used (50 initial states per task)
  vla_adp_patched_files/            patched VLA-ADP evaluator, for reference
expected_sha256.txt                 hashes of the frozen evaluators, configs and scorer weights
```

Each `raw*/` folder holds one `task_*.json` per task and method, with the per-episode outcomes. All tables
in the paper are computed from these files.

## Setup

Upstream code, pinned to the commits we used:

| Repository | Commit | Our change |
|---|---|---|
| [moojink/openvla-oft](https://github.com/moojink/openvla-oft) | `e4287e94541f459edc4feabc4e181f537cd569a8` | `third_party/openvla_oft.patch` |
| [chen7086/VLA-ADP](https://github.com/chen7086/VLA-ADP) | `d7094b09a4996847772c1fa975f09d863e1b759a` | `third_party/vla_adp.patch` plus `third_party/vla_adp_configs/*.json` in the repo root |
| [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | none |

```bash
git clone https://github.com/moojink/openvla-oft && git -C openvla-oft checkout e4287e94541f459edc4feabc4e181f537cd569a8
git -C openvla-oft apply ../third_party/openvla_oft.patch
git clone https://github.com/chen7086/VLA-ADP && git -C VLA-ADP checkout d7094b09a4996847772c1fa975f09d863e1b759a
git -C VLA-ADP apply ../third_party/vla_adp.patch && cp third_party/vla_adp_configs/*.json VLA-ADP/
git clone https://github.com/Lifelong-Robot-Learning/LIBERO && git -C LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
```

Install the environment as described in the OpenVLA-OFT repository (Python 3.10, PyTorch with CUDA,
LIBERO with `MUJOCO_GL=egl`). Copy `pruning/` into the OpenVLA-OFT tree, so that it is at `$OFT_BASE/pruning`.

Policy checkpoints (Hugging Face, pinned revisions; they are listed in
`experiments/libero_final_5methods_20261201/run_partition.py`):

| Use | Checkpoint | Revision |
|---|---|---|
| Spatial specialist | `moojink/openvla-7b-oft-finetuned-libero-spatial` | `6d0231af0e48c5985f1ff86908f4674b84bc049b` |
| Object specialist | `moojink/openvla-7b-oft-finetuned-libero-object` | `4c89574e1c538b6c102f43f0526d60a9d3650148` |
| Goal specialist | `moojink/openvla-7b-oft-finetuned-libero-goal` | `c2d0f9fbbd82674683b397ff923168a12f6a307b` |
| LIBERO-Long specialist | `moojink/openvla-7b-oft-finetuned-libero-10` | `95220f9a3421a7ff12d4218e73d09ade830fa9a3` |
| Shared across suites | `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` | `638918f3d1c2e43a39a8a20772bdb8b91835e4b7` |

The VLA-ADP baseline uses the same checkpoints with VLA-ADP's evaluator. The hashes of its checkpoint files
are in `third_party/adp_checkpoint_sha256.txt`.

### Environment variables used by the scripts

| Variable | Meaning | Default |
|---|---|---|
| `OFT_BASE` | OpenVLA-OFT tree inside the container | `/workspace/openvla_oft` |
| `CONTAINER` | Docker container that runs the rollouts | `openvla` |
| `STAGE` | container directory with the staged scripts (LIBERO-Long launchers) | required |
| `HF_HUB_CACHE` | Hugging Face cache | `~/.cache/huggingface/hub` |
| `ADP_CKPT_ROOT` | optional: VLA-ADP checkpoint folders, checked by `preflight.sh` | unset |

The launchers run each script inside a Docker container with `docker exec` and spread the tasks over
GPUs 2–5 (`partitions.tsv`). Change the GPU indices in the launchers to fit your machine.

## Check the frozen files

```bash
bash experiments/preflight.sh            # or: sha256sum -c expected_sha256.txt
```

`pruning/eval/sr_mlp_variants_50t.py`, `pruning/eval/sr_speed_all.py`, the patched VLA-ADP evaluator
(`run_libero_eval_prune_v2.py`) and the scorer weights are kept byte-identical to the versions used for the
paper, and the run scripts check their hashes. Do not edit them, or the checks fail.

## Reproducing the tables

Rollouts: 50 initial states per task, 500 per suite. Run the launchers from their own folder.

| Paper | What | Command (in `experiments/`) | Raw results |
|---|---|---|---|
| Table 1 | Matched comparison, suite-specific checkpoints | `libero_final_5methods_20261201/launch.sh --capped-hybrid`, `--uncapped-hybrid`; LIBERO-Long block: `--long-table1` and `long_sequential_mlp_20261207/launch.sh evaluate $STAGE`, `launch_uncapped.sh` | `libero_final_5methods_20261201/raw/`, `long_table1_20261203/raw/`, `long_sequential_mlp_20261207/raw*/` |
| Table 2 | Agent-only pruning | `reviewer_eval/run_overnight.sh` | `reviewer_eval/raw/agent_only_*`, `shared_agent_*` |
| Tables 3, 4 | Component ablations, leave-one-role-out (Goal) | `reviewer_eval/run_overnight.sh`, `reviewer_eval/run_goal_ablations.sh` | `reviewer_eval/raw/` |
| Tables 5, 6 | Checkpoint shared across suites | `libero_final_5methods_20261201/launch.sh --shared-dual30`, `--shared-unpruned` | `shared_dual30_20261202/raw/` |
| Tables 7, 8 | LIBERO-Long and the sequential-scorer ablations | `long_sequential_mlp_20261207/launch.sh {collect,train,evaluate} $STAGE`, `launch_ablations.sh` | `long_sequential_mlp_20261207/raw*/` |
| Table 9 | Scorer–teacher agreement | `reviewer_eval/run_overnight.sh` | `reviewer_eval/raw/scorer_audit` |
| Tables 10, 11 | Latency | `reviewer_eval/run_overnight.sh`; `pruning/bench/bench_speed_clean.py` | `reviewer_eval/raw/latency` |
| Table 12 | FLOPs speedup | `python analysis/flops_speedup.py` | — |
| Table 13 | Dual-40 and dynamic split | `libero_final_5methods_20261201/launch.sh --dynamic-splits` | `raw/dual30_dynamic`, `raw/dual40_*` |
| Table 14 | No motion gate | `libero_final_5methods_20261201/launch.sh --no-gate-dual30` | `raw/*_no_gate` |
| Repeat runs | Reproducibility of ADP and ours | `launch.sh --repeat-capped-adp`, `--repeat-capped-hybrid` | `*_repeat_20261202/` |
| Statistics | McNemar p-values and task-level bootstrap CIs | `cd experiments && python ../analysis/task_bootstrap_ci.py` | — |

`summarize*.py` in each folder rebuilds the table rows from the raw files.

### Training the scorers

* Base scorers: `pruning/mlp/gen_prune_mlp_data.py` and `gen_wrist_mlp_data.py` produce the training data,
  and `train_prune_mlp.py` and `train_wrist_mlp.py` train the scorers. The generated data (1.4–4.4 GB) is not
  included; the scripts regenerate it from the simulator.
* Part-aware Goal scorer: `experiments/agent_part_mlp_20261201/launch.sh` (generate, then train).
* Sequential LIBERO-Long scorer: `experiments/long_sequential_mlp_20261207/launch.sh collect|train $STAGE`.

The trained checkpoints used in the paper are included. Their hashes are in `expected_sha256.txt`.

## Known gaps

* The 0.32 ms timing of the sequential LIBERO-Long scorer was measured in an interactive session, and there is
  no separate script for it. `pruning/eval/time_scorers.py` times the base scorers in the same way.
* Some p-values in Tables 3, 4, 8 and 14 and the "States 2–49" column of Table 1 were computed with short
  ad-hoc scripts. They follow directly from the raw `task_*.json` files with the McNemar test in
  `analysis/task_bootstrap_ci.py`.
* The matched rollout comparisons used two RTX PRO 6000 Blackwell Max-Q GPUs and two RTX PRO
  5000 Blackwell GPUs, with the same task-to-GPU assignment across methods. The matched latency
  benchmark used one RTX PRO 6000 Blackwell GPU.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The patches and the patched
file under `third_party/` modify OpenVLA-OFT, VLA-ADP and LIBERO and keep their licenses
(see `THIRD_PARTY_NOTICES.md`).

## Citation

```bibtex
@article{nyein2026objectcentric,
  title   = {Object-Centric Spatial Token Pruning for Vision-Language-Action Models},
  author  = {Nyein, Han Nwae and Jeon, Sangryul},
  journal = {IEEE Access},
  note    = {Under review},
  year    = {2026}
}
```
