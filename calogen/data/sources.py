import json
import os
import threading
from typing import Tuple

import h5py
import numpy as np

from .data_util import TruthFormat
from .io import _read_rows

# HDF5 read-cache settings — small enough for per-worker handles
_H5_RDCC = {"rdcc_nbytes": 64 * 1024 * 1024, "rdcc_nslots": 4093}


class HDF5Source:
    """Lazy HDF5 reader — one per worker, pickle-safe.

    Opens the file on first access in each worker.  __getstate__ drops
    the file handle so DataLoader multiprocessing works.
    """

    def __init__(self, file_path: str, truth_format: TruthFormat) -> None:
        self.file_path = file_path
        self._file = None
        self._lock = threading.Lock()
        with h5py.File(self.file_path, "r") as handle:
            self._length = int(handle[truth_format.data_key].shape[0])
        self.truth_format = truth_format

    def __len__(self) -> int:
        return self._length

    def _get_file(self):
        if self._file is None:
            with self._lock:
                if self._file is None:  # double-check under lock
                    self._file = h5py.File(self.file_path, "r", **_H5_RDCC)
        return self._file

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def read_rows(self, indices: np.ndarray, condition_keys: list[str]) -> dict[str, np.ndarray]:
        handle = self._get_file()
        showers = _read_rows(handle[self.truth_format.data_key], indices)
        energies = _read_rows(handle[self.truth_format.energy_key], indices)
        condition_arrays = []
        for key in condition_keys:
            assert key in handle, f"Condition key '{key}' not found in HDF5 file."
            condition_arrays.append(_read_rows(handle[key], indices))
        
        return {
            "showers": showers,
            "energies": energies,
            "conditions": np.stack(condition_arrays, axis=1).reshape(indices.shape[0], -1) if len(condition_keys) > 0 else np.zeros((len(indices), 0), dtype=np.float32),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None  # don't pickle the file handle
        state["_lock"] = None  # locks aren't picklable
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

class MemmapSource:
    def __init__(self, meta_path: str, truth_format: TruthFormat) -> None:
        self.truth_format = truth_format
        self.meta_path = meta_path
        with open(meta_path, "r") as f:
            self._meta = json.load(f)
        self._lock = threading.Lock()
        self._arrays = None
        self._length = None

    def __len__(self) -> int:
        if self._arrays is None:
            self._get_arrays()

        return int(self._arrays["x"].shape[0])

    def _get_arrays(self):
        if self._arrays is None:
            with self._lock:
                if self._arrays is None:          # double-check under lock
                    with open(self.meta_path, "r") as f:
                        meta = json.load(f)
                    arrays = {}
                    for name, info in meta["fields"].items():
                        fp = os.path.join(os.path.dirname(self.meta_path), info["file"])
                        arrays[name] = np.memmap(
                            fp, mode="r",
                            dtype=info["dtype"], shape=tuple(info["shape"]),
                        )
                    self._arrays = arrays
                    self._length = int(arrays["x"].shape[0])
        return self._arrays

    def read_rows(self, indices: np.ndarray, condition_keys: list[str]) -> dict[str, np.ndarray]:
        arrays = self._get_arrays()
        cached_keys = tuple(self._meta["condition_keys"])
        lookup = {key: i for i, key in enumerate(cached_keys)}
        missing = [key for key in condition_keys if key not in lookup]
        if missing:
            raise ValueError(f"Condition keys {missing} not found in memmap cache. Available keys: {cached_keys}")
        condition_idx = [lookup[key] for key in condition_keys]
        return {
            "showers": arrays["x"][indices],
            "energies": arrays["e"][indices],
            "conditions": arrays["c"][indices][:, condition_idx].reshape(indices.shape[0], -1) if len(condition_keys) > 0 else np.zeros((len(indices), 0), dtype=np.float32),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None      # memmaps aren't picklable
        state["_lock"] = None        # locks aren't picklable
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def close(self):
        # Memmap files don't need to be closed, but we can delete the arrays to free memory
        pass
    