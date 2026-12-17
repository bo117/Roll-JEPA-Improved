# Roll-JEPA Improved — AMD ROCm reproduction and evaluation utilities

This repository contains a reproduction of [Roll-JEPA](https://github.com/teee000/Roll-JEPA) (LIBERO 40-task joint training) on an AMD Radeon Cloud instance, plus optional evaluation-time utilities that are non-invasive to the original recipe.

## What is new

- `Roll-JEPA/opt_eval.py`: evaluation overrides supporting
  - temporal ensembling of overlapping action chunks (`OPT_TEMPORAL_M`, `OPT_PLAN_EVERY`);
  - multi-checkpoint action averaging (`OPT_CKPTS`);
  - execution-horizon override (`OPT_EXEC_HORIZON`).
- `Roll-JEPA/eval_opt_parallel.py`: parallel evaluator wrapper that uses `OptEvaluator` (same CLI as the original `eval_parallel_roll_jepa.py`).
- `Roll-JEPA/make_soup.py`: average weights across checkpoints of the same run (checkpoint soup).
- `Roll-JEPA/configs/roll_jepa_local.yaml`: local dataset/stats paths used on the Radeon Cloud machine.

Default behaviour of the original scripts is unchanged; all improvements are opt-in through the new files/environment variables.

## Environment used

- AMD Radeon Cloud Notebook, 1 GPU (Radeon, 51.5 GB visible VRAM, ROCm 7.2.4)
- Ubuntu 24.04, Python 3.12 (`/opt/venv`), `torch 2.10.0+rocm7.2.4`, `torchvision 0.25.0+rocm7.2.4`
- LIBERO (from the provided `LIBERO-master.zip`), `mujoco 3.3.7`, `robosuite 1.4.1`, `gym 0.26.2`
- 224x224 dataset rendered from the ModelScope `yangfan97/roll_jepa_libero` archives: 2,000 episodes / 338,575 frames, render time 458 s with 12 workers. `verify_224.py` passed all 2,000 episodes; `check_224.py loader` passed. `check_224.py cameras` differs by 6 pixels on one agentview frame (AMD EGL rounding, max diff 39/255) and is otherwise pixel-identical.
- LIBERO/PyTorch 2.10 compatibility: `libero/libero/benchmark/__init__.py` needs `torch.load(init_states_path, weights_only=False)`.

## Training

`train_roll_jepa.py --config configs/roll_jepa_local.yaml --seed 8` (unfreeze@30, 45 epochs, batch 192) completed in ~7.5 h on the Radeon GPU (about 6.5 min/epoch while the backbone is frozen and 15-18 min/epoch after unfreezing at epoch 30).

Two complete runs (seed 8 and seed 1, 45 epochs each) were finished. A third seed was stopped at epoch 8 because the 24 h instance window did not leave enough time for a full run plus evaluation.

## Evaluation results (epoch 44 checkpoint, 50 trials/task)

Baseline seed 8:

| Suite | Success | Rate | Complete |
|---|---:|---:|---|
| libero_goal | 477 / 500 | 95.40% | yes |
| libero_spatial | 487 / 500 | 97.40% | yes |
| libero_object | 497 / 500 | 99.40% | yes |
| libero_10 | 245 / 250 | 98.00% | **no** (250 episodes skipped after 900 s chunk timeouts in first pass; full rerun was in progress when the instance was shut down) |

Seed 1 checkpoints were saved locally but evaluation did not complete before the instance shutdown. The original project reports 96.70% overall (1934/2000) at epoch 44 with seed 8; the incomplete numbers above are not directly comparable.

## Reproducibility notes

- The rendered dataset, LIBERO checkout, logs, and original scripts are not included in this repository (the dataset is ~36 GiB).
- Model checkpoints are not stored in this repository (each 189-279 MB); they were backed up locally at `D:\dpa-1212\work\attack\rj_backup\checkpoints\` for the experiment session.
