"""Pack wrist-camera PNG frames and arrays for fast random-access training on network disks."""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def build_suite(suite, dataset_dir, output_root, camera):
    final_dir = Path(output_root) / suite
    manifest_path = final_dir / 'manifest.json'
    if manifest_path.is_file():
        try:
            if json.loads(manifest_path.read_text())['complete']:
                log(suite, 'already complete')
                return suite
        except Exception:
            pass
    final_dir.mkdir(parents=True, exist_ok=True)
    tasks = sorted(p for p in Path(dataset_dir).iterdir() if p.is_dir())
    tmp_blob = final_dir / 'images.pngpack.tmp'
    offsets = [0]
    actions, proprio, episodes, task_names = [], [], [], []
    started = time.time()
    with open(tmp_blob, 'wb', buffering=8 * 1024 * 1024) as out:
        for task_id, task_dir in enumerate(tasks):
            files = sorted((task_dir / 'demo_clean' / 'data').glob('*.hdf5'))
            if not files:
                continue
            task_names.append(task_dir.name)
            for file_index, path in enumerate(files):
                with h5py.File(path, 'r') as f:
                    action = f['action'][()].astype(np.float32)
                    pose = f['proprio'][:, :7].astype(np.float32)
                    rgb = f['observation'][camera]['rgb']
                    length = int(action.shape[0])
                    for t in range(length):
                        buf = np.asarray(rgb[t], dtype=np.uint8)
                        out.write(memoryview(buf))
                        offsets.append(offsets[-1] + len(buf))
                actions.append(action)
                proprio.append(pose)
                episodes.append({'length': length, 'task_local_id': task_id})
                if (file_index + 1) % 25 == 0:
                    log(suite, 'episodes', file_index + 1, 'frames', len(offsets) - 1,
                        'GB', round(offsets[-1] / 1e9, 2), 'elapsed', round(time.time() - started, 1))
    np.save(final_dir / 'actions.tmp.npy', np.concatenate(actions).astype(np.float32))
    np.save(final_dir / 'proprio.tmp.npy', np.concatenate(proprio).astype(np.float32))
    np.save(final_dir / 'offsets.tmp.npy', np.asarray(offsets, dtype=np.int64))
    os.replace(tmp_blob, final_dir / 'images.pngpack')
    os.replace(final_dir / 'actions.tmp.npy', final_dir / 'actions.npy')
    os.replace(final_dir / 'proprio.tmp.npy', final_dir / 'proprio.npy')
    os.replace(final_dir / 'offsets.tmp.npy', final_dir / 'offsets.npy')
    manifest_path.write_text(json.dumps({
        'complete': True, 'suite': suite, 'task_names': task_names, 'episodes': episodes,
        'frames': len(offsets) - 1, 'blob_bytes': offsets[-1],
    }))
    log(suite, 'DONE frames', len(offsets) - 1, 'GB', round(offsets[-1] / 1e9, 2),
        'elapsed', round(time.time() - started, 1))
    return suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', default='/data/packed_wrist_v1')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    camera = list(config.dataset.camera_names)[0]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output).free
    log('output', output, 'free_GB', round(free / 1e9, 2), 'camera', camera)
    suites = list(config.dataset.task_suites)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(build_suite, suite, config.dataset.dataset_dirs[suite], output, camera)
                   for suite in suites]
        for future in as_completed(futures):
            log('FINISHED', future.result())
    log('CACHE_DONE', output)


if __name__ == '__main__':
    main()
