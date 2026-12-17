from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from utils.image_preprocess_roll_jepa import decode_rgb_png, prepare_libero_rgb_uint8


class LiberoJEPAProprioActionDataset(Dataset):
    def __init__(self, dataset_dir, camera_names, image_size=(224, 224),
                 action_chunk_size=8, data_mode="clean",
                 hdf5_cache_size=8, use_proprio=True):
        self.dataset_dir = Path(dataset_dir)
        self.camera_names = tuple(camera_names)
        self.image_size = tuple(image_size)
        self.action_chunk_size = action_chunk_size
        self.hdf5_cache_size = hdf5_cache_size
        self.use_proprio = use_proprio
        self.file_cache = OrderedDict()
        self.episodes = []
        self.task_names = []
        self.task_to_id = {}

        split_name = f"demo_{data_mode}"
        task_dirs = sorted(path for path in self.dataset_dir.iterdir() if path.is_dir())
        for task_dir in task_dirs:
            files = sorted((task_dir / split_name / "data").glob("*.hdf5"))
            if not files:
                continue
            task_id = len(self.task_names)
            self.task_names.append(task_dir.name)
            self.task_to_id[task_dir.name] = task_id
            for path in files:
                with h5py.File(path, "r") as file:
                    length = file["action"].shape[0]
                if length >= 2:
                    self.episodes.append((path, task_id, length))

        if not self.episodes:
            raise ValueError(f"No episodes found under {self.dataset_dir}")
        lengths = np.array([episode[2] for episode in self.episodes], dtype=np.int64)
        self.episode_ends = np.cumsum(lengths)
        self.episode_starts = self.episode_ends - lengths

    def __len__(self):
        return int(self.episode_ends[-1])

    def _locate(self, index):
        episode_index = int(np.searchsorted(self.episode_ends, index, side="right"))
        anchor = index - int(self.episode_starts[episode_index])
        return self.episodes[episode_index], anchor

    @staticmethod
    def _read_indices(dataset, indices):
        unique, inverse = np.unique(np.asarray(indices, dtype=np.int64), return_inverse=True)
        return dataset[unique][inverse]

    def _read_image(self, file, camera, index):
        buffer = file["observation"][camera]["rgb"][index]
        if isinstance(buffer, np.ndarray) and buffer.ndim == 3:
            if buffer.dtype != np.uint8 or buffer.shape[2] != 3:
                raise ValueError(f"Expected HWC uint8 RGB image, got {buffer.shape} {buffer.dtype}")
            rgb = buffer
        else:
            rgb = decode_rgb_png(buffer)
        return prepare_libero_rgb_uint8(rgb, camera, self.image_size)

    def _get_file(self, path):
        if self.hdf5_cache_size <= 0:
            return h5py.File(path, "r")
        if path in self.file_cache:
            self.file_cache.move_to_end(path)
            return self.file_cache[path]
        file = h5py.File(path, "r")
        self.file_cache[path] = file
        if len(self.file_cache) > self.hdf5_cache_size:
            _, oldest = self.file_cache.popitem(last=False)
            oldest.close()
        return file

    def close(self):
        for file in self.file_cache.values():
            file.close()
        self.file_cache.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _action_indices(self, anchor, length):
        indices = np.arange(anchor, anchor + self.action_chunk_size)
        mask = indices < length
        return np.clip(indices, 0, length - 1), mask

    def __getitem__(self, index):
        (path, task_id, length), anchor = self._locate(index)
        action_indices, action_mask = self._action_indices(anchor, length)
        next_indices, next_mask = self._action_indices(
            anchor + self.action_chunk_size, length
        )
        future_anchor = min(anchor + self.action_chunk_size, length - 1)
        future_observation_mask = anchor + self.action_chunk_size < length
        file = self._get_file(path)

        actions = self._read_indices(file["action"], action_indices).astype(np.float32)
        next_actions = self._read_indices(file["action"], next_indices).astype(np.float32)
        actions *= action_mask[:, None].astype(np.float32)
        next_actions *= next_mask[:, None].astype(np.float32)
        poses = {}
        if self.use_proprio:
            proprio = file["proprio"]
            for key, frame in (("state", anchor), ("future_state", future_anchor)):
                poses[key] = torch.from_numpy(proprio[frame, :7].astype(np.float32)).unsqueeze(0)
        pixel_values = np.stack([
            self._read_image(file, camera, anchor) for camera in self.camera_names
        ])
        future_pixel_values = np.stack([
            self._read_image(file, camera, future_anchor) for camera in self.camera_names
        ])
        if self.hdf5_cache_size <= 0:
            file.close()

        return {
            "pixel_values": torch.from_numpy(pixel_values),
            "future_pixel_values": torch.from_numpy(future_pixel_values),
            "future_observation_mask": torch.tensor(future_observation_mask, dtype=torch.bool),
            **poses,
            "action_sequence": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
            "next_action_sequence": torch.from_numpy(next_actions),
            "next_action_mask": torch.from_numpy(next_mask),
            "task_id": torch.tensor(task_id, dtype=torch.long),
        }


class LiberoJointJEPAProprioDataset(Dataset):
    def __init__(self, dataset_dirs, task_suites, camera_names, image_size=(224, 224),
                 action_chunk_size=8, data_mode="clean", hdf5_cache_size=8, use_proprio=True):
        self.task_suites = tuple(task_suites)
        self.datasets = []
        self.task_names = []
        self.task_to_id = {}
        self.episodes = []
        for suite in self.task_suites:
            dataset = LiberoJEPAProprioActionDataset(
                dataset_dir=dataset_dirs[suite],
                camera_names=camera_names,
                image_size=image_size,
                action_chunk_size=action_chunk_size,
                data_mode=data_mode,
                hdf5_cache_size=hdf5_cache_size,
                use_proprio=use_proprio,
            )
            local_to_global = {}
            for local_id, task_name in enumerate(dataset.task_names):
                if task_name in self.task_to_id:
                    raise ValueError(f"Duplicate task name across suites: {task_name}")
                global_id = len(self.task_names)
                self.task_names.append(task_name)
                self.task_to_id[task_name] = global_id
                local_to_global[local_id] = global_id
            for path, local_id, length in dataset.episodes:
                self.episodes.append((path, local_to_global[local_id], length))
            self.datasets.append(dataset)
        self.cumulative_sizes = np.cumsum([len(dataset) for dataset in self.datasets])

    def __len__(self):
        return int(self.cumulative_sizes[-1])

    def __getitem__(self, index):
        suite_index = int(np.searchsorted(self.cumulative_sizes, index, side="right"))
        previous_size = 0 if suite_index == 0 else int(self.cumulative_sizes[suite_index - 1])
        local_index = index - previous_size
        dataset = self.datasets[suite_index]
        sample = dataset[local_index]
        local_task_id = int(sample["task_id"])
        task_name = dataset.task_names[local_task_id]
        sample["task_id"] = torch.tensor(self.task_to_id[task_name], dtype=torch.long)
        return sample

    def close(self):
        for dataset in self.datasets:
            dataset.close()


class PackedLiberoJEPAProprioDataset(Dataset):
    """Random-access dataset backed by contiguous packed wrist PNGs and small arrays."""

    def __init__(self, packed_root, task_suites, camera_names, action_chunk_size=16,
                 use_proprio=True):
        self.packed_root = Path(packed_root)
        self.task_suites = tuple(task_suites)
        self.camera_names = tuple(camera_names)
        self.action_chunk_size = int(action_chunk_size)
        self.use_proprio = bool(use_proprio)
        self.task_names = []
        self.task_to_id = {}
        self.episodes = []
        self.suites = []
        cumulative = []
        total_frames = 0
        for suite in self.task_suites:
            suite_dir = self.packed_root / suite
            manifest = json.loads((suite_dir / 'manifest.json').read_text())
            if not manifest.get('complete'):
                raise RuntimeError(f'Incomplete packed cache for {suite}')
            mapping = {}
            for local_id, name in enumerate(manifest['task_names']):
                if name in self.task_to_id:
                    raise ValueError(f'Duplicate task name across suites: {name}')
                global_id = len(self.task_names)
                self.task_names.append(name)
                self.task_to_id[name] = global_id
                mapping[local_id] = global_id
            lengths = np.asarray([ep['length'] for ep in manifest['episodes']], dtype=np.int64)
            ends = np.cumsum(lengths)
            starts = ends - lengths
            task_ids = np.asarray([mapping[ep['task_local_id']] for ep in manifest['episodes']], dtype=np.int64)
            blob = np.memmap(suite_dir / 'images.pngpack', dtype=np.uint8, mode='r')
            offsets = np.load(suite_dir / 'offsets.npy', mmap_mode='r')
            actions = np.load(suite_dir / 'actions.npy', mmap_mode='r')
            proprio = np.load(suite_dir / 'proprio.npy', mmap_mode='r')
            if len(offsets) != manifest['frames'] + 1 or len(actions) != manifest['frames'] or len(proprio) != manifest['frames']:
                raise RuntimeError(f'Packed cache length mismatch for {suite}')
            self.suites.append({
                'blob': blob, 'offsets': offsets, 'actions': actions, 'proprio': proprio,
                'starts': starts, 'ends': ends, 'lengths': lengths, 'task_ids': task_ids,
                'frames': manifest['frames'],
            })
            total_frames += int(manifest['frames'])
            cumulative.append(total_frames)
            for ep, global_id in zip(manifest['episodes'], task_ids):
                self.episodes.append((suite, int(global_id), int(ep['length'])))
        self.cumulative_sizes = np.asarray(cumulative, dtype=np.int64)

    def __len__(self):
        return int(self.cumulative_sizes[-1])

    @staticmethod
    def _decode(blob, offsets, frame):
        start = int(offsets[frame])
        end = int(offsets[frame + 1])
        buffer = np.asarray(blob[start:end], dtype=np.uint8)
        rgb = decode_rgb_png(buffer)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    def __getitem__(self, index):
        suite_index = int(np.searchsorted(self.cumulative_sizes, index, side='right'))
        previous = 0 if suite_index == 0 else int(self.cumulative_sizes[suite_index - 1])
        local_index = int(index) - previous
        data = self.suites[suite_index]
        episode_index = int(np.searchsorted(data['ends'], local_index, side='right'))
        start = int(data['starts'][episode_index])
        length = int(data['lengths'][episode_index])
        anchor = local_index - start
        chunk = self.action_chunk_size

        action_positions = np.arange(anchor, anchor + chunk)
        action_mask = action_positions < length
        action_positions = np.clip(action_positions, 0, length - 1)
        next_positions = np.arange(anchor + chunk, anchor + 2 * chunk)
        next_mask = next_positions < length
        next_positions = np.clip(next_positions, 0, length - 1)
        actions = np.array(data['actions'][start + action_positions], dtype=np.float32, copy=True)
        next_actions = np.array(data['actions'][start + next_positions], dtype=np.float32, copy=True)
        actions *= action_mask[:, None].astype(np.float32)
        next_actions *= next_mask[:, None].astype(np.float32)

        future_anchor = min(anchor + chunk, length - 1)
        future_local = start + future_anchor
        future_mask = anchor + chunk < length
        blob, offsets = data['blob'], data['offsets']
        pixel_values = np.stack([self._decode(blob, offsets, local_index) for _ in self.camera_names])
        future_pixel_values = np.stack([self._decode(blob, offsets, future_local) for _ in self.camera_names])
        sample = {
            'pixel_values': torch.from_numpy(pixel_values),
            'future_pixel_values': torch.from_numpy(future_pixel_values),
            'future_observation_mask': torch.tensor(future_mask, dtype=torch.bool),
            'action_sequence': torch.from_numpy(actions),
            'action_mask': torch.from_numpy(action_mask),
            'next_action_sequence': torch.from_numpy(next_actions),
            'next_action_mask': torch.from_numpy(next_mask),
            'task_id': torch.tensor(int(data['task_ids'][episode_index]), dtype=torch.long),
        }
        if self.use_proprio:
            state = np.array(data['proprio'][local_index, :7], dtype=np.float32, copy=True)
            future_state = np.array(data['proprio'][future_local, :7], dtype=np.float32, copy=True)
            sample['state'] = torch.from_numpy(state).unsqueeze(0)
            sample['future_state'] = torch.from_numpy(future_state).unsqueeze(0)
        return sample

    def close(self):
        for data in self.suites:
            for key in ('blob', 'offsets', 'actions', 'proprio'):
                mm = getattr(data[key], '_mmap', None)
                if mm is not None:
                    mm.close()


def create_jepa_dataset(config):
    packed_root = config.dataset.get("packed_cache_dir")
    if packed_root and (Path(packed_root) / list(config.dataset.task_suites)[0] / "manifest.json").is_file():
        return PackedLiberoJEPAProprioDataset(
            packed_root=packed_root,
            task_suites=list(config.dataset.task_suites),
            camera_names=list(config.dataset.camera_names),
            action_chunk_size=config.common.action_chunk_size,
            use_proprio=config.model.use_proprio,
        )
    return LiberoJointJEPAProprioDataset(
        dataset_dirs=config.dataset.dataset_dirs,
        task_suites=list(config.dataset.task_suites),
        camera_names=list(config.dataset.camera_names),
        image_size=tuple(config.dataset.image_size),
        action_chunk_size=config.common.action_chunk_size,
        data_mode=config.dataset.data_mode,
        use_proprio=config.model.use_proprio,
        hdf5_cache_size=config.system.get("hdf5_cache_size", 8),
    )


def collate_fn(batch):
    return default_collate(batch)


class ThreadedBatchLoader:
    """In-process async batch loader that avoids PyTorch worker shared memory.

    HDF5 reads and PNG decoding release the GIL, so a thread pool hides the remote-disk
    latency without serializing image batches through /dev/shm.
    """

    def __init__(self, dataset, batch_size, *, seed=0, num_threads=32):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.num_threads = int(num_threads)
        self.epoch = 0
        self._pool = ThreadPoolExecutor(max_workers=self.num_threads, thread_name_prefix="libero-load")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.dataset) // self.batch_size

    def _submit(self, order, start):
        indices = order[start:start + self.batch_size]
        return [self._pool.submit(self.dataset.__getitem__, int(index)) for index in indices]

    def __iter__(self):
        self.epoch += 1
        order = np.random.default_rng(self.seed * 100003 + self.epoch).permutation(len(self.dataset))
        n_batches = len(self)
        if n_batches == 0:
            return
        current = self._submit(order, 0)
        for batch_index in range(n_batches):
            samples = [future.result() for future in current]
            batch = collate_fn(samples)
            if batch_index + 1 < n_batches:
                current = self._submit(order, (batch_index + 1) * self.batch_size)
            yield batch

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)


__all__ = [
    "LiberoJointJEPAProprioDataset", "PackedLiberoJEPAProprioDataset",
    "ThreadedBatchLoader", "collate_fn", "create_jepa_dataset",
]
