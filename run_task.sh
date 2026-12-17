#!/usr/bin/env bash
set -euo pipefail
cd /code/workspace
PY=python3
export LIBERO_HOME=/data/LIBERO-master
export LIBERO_CONFIG_PATH=/data/libero_config
export LIBERO_RAW_DIR=/data/libero_dataset_original
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="/data/LIBERO-master:/code/workspace/Roll-JEPA:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /data/checkpoints /data/logs /data/tmp
# DataLoader workers share large uint8 image batches through filesystem-backed storage;
# keep those temporary tensors on the large persistent disk instead of tiny /dev/shm or /tmp.
export TMPDIR=/data/tmp TMP=/data/tmp TEMP=/data/tmp XDG_RUNTIME_DIR=/data/tmp
find /data/tmp -maxdepth 1 -type f -name 'torch_*' -delete 2>/dev/null || true
cmd="${1:-}"
shift || true
case "$cmd" in
  prepare)
    $PY -u Roll-JEPA/pipeline_prepare.py 2>&1 | tee -a /data/logs/prepare.log
    ;;
  train)
    run_name="${1:?run_name}"; seed="${2:-8}"
    $PY -u Roll-JEPA/bootstrap_runtime.py train 2>&1 | tee -a "/data/logs/bootstrap_${run_name}.log"
    $PY -u Roll-JEPA/train_roll_jepa.py --config Roll-JEPA/configs/roll_jepa_data.yaml \
      --save_dir /data/checkpoints --run_name "$run_name" --seed "$seed" 2>&1 | tee -a "/data/logs/train_${run_name}.log"
    ;;
  stats)
    # Lightweight resume path: rendered data is already on /data; only compute norm stats.
    $PY -m pip install --no-cache-dir -q -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60 h5py omegaconf tqdm \
      || $PY -m pip install --no-cache-dir -q --timeout 60 h5py omegaconf tqdm
    cd /code/workspace/Roll-JEPA
    $PY -u scripts/calculate_joint_stats_roll_jepa.py --config configs/roll_jepa_data.yaml 2>&1 | tee -a /data/logs/stats_runner.log
    $PY - <<'PY'
import json
p = '/data/libero_dataset_hdf5_224/libero_all_stats_proprio7.json'
d = json.load(open(p, encoding='utf-8'))['libero']
assert d['meta']['valid_files'] == 2000, d['meta']
assert d['meta']['total_frames'] == 338575, d['meta']
assert d['action']['dim'] == 7 and d['proprio']['dim'] == 7
print('STATS_VERIFIED', d['meta']['valid_files'], d['meta']['total_frames'], p)
PY
    ;;
  cache)
    $PY -m pip install --no-cache-dir -q -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60 h5py omegaconf tqdm \
      || $PY -m pip install --no-cache-dir -q --timeout 60 h5py omegaconf tqdm
    $PY -u Roll-JEPA/scripts/build_wrist_cache.py --config Roll-JEPA/configs/roll_jepa_data.yaml --output /data/packed_wrist_v1 --workers 4 2>&1 | tee -a /data/logs/cache.log
    echo CACHE_VERIFIED
    ;;
  eval)
    run_name="${1:?run_name}"; ckpt="${2:?checkpoint}"; suite="${3:?suite}"; epoch="${4:-44}"
    extra="${5:-}"
    out="/data/eval/${run_name}/${suite}/checkpoint_epoch_${epoch}${extra:+_$extra}"
    rm -rf "$out"
    $PY -u Roll-JEPA/bootstrap_runtime.py eval 2>&1 | tee -a "/data/logs/bootstrap_eval.log"
    $PY -u Roll-JEPA/eval_parallel_roll_jepa.py --config Roll-JEPA/configs/roll_jepa_data.yaml \
      --checkpoint "/data/checkpoints/${run_name}/${ckpt}" --task_suite "$suite" \
      --num_workers "${EVAL_WORKERS:-12}" --chunk_timeout "${CHUNK_TIMEOUT:-0}" --num_trials "${NUM_TRIALS:-50}" \
      --max_tasks 0 --max_steps 0 --seed 8 --no_video --output_dir "$out" 2>&1 | tee -a "/data/logs/eval_${run_name}_${suite}.log"
    ;;
  eval_opt)
    run_name="${1:?run_name}"; ckpt="${2:?checkpoint}"; suite="${3:?suite}"; epoch="${4:-44}"
    out="/data/eval/${run_name}/${suite}/checkpoint_epoch_${epoch}_opt"
    rm -rf "$out"
    $PY -u Roll-JEPA/bootstrap_runtime.py eval 2>&1 | tee -a "/data/logs/bootstrap_eval.log"
    $PY -u Roll-JEPA/eval_opt_parallel.py --config Roll-JEPA/configs/roll_jepa_data.yaml \
      --checkpoint "/data/checkpoints/${run_name}/${ckpt}" --task_suite "$suite" \
      --num_workers "${EVAL_WORKERS:-12}" --chunk_timeout "${CHUNK_TIMEOUT:-0}" --num_trials "${NUM_TRIALS:-50}" \
      --max_tasks 0 --max_steps 0 --seed 8 --no_video --output_dir "$out" 2>&1 | tee -a "/data/logs/evalopt_${run_name}_${suite}.log"
    ;;
  *)
    echo "usage: run_task.sh prepare|train|eval|eval_opt ..." >&2; exit 2
    ;;
esac
echo TASK_DONE "$cmd"
