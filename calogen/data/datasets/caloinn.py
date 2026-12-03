import os
from typing import Any, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchgen import local

from calogen.core.caloch_eval import HighLevelFeatures as HLF

from .. import data_util
from ..sources import HDF5Source, MemmapSource

dtype = torch.get_default_dtype()


class CaloINNDataset(Dataset):
    """Processes raw HDF5 data on-the-fly per batch.

    Mirror legacy _CaloINNDataset 

    Stores ONLY split indices (no data).  Preprocessing happens in
    __getitems__, which is called once per batch by the DataLoader.

    Preprocessing pipeline (matches legacy data_util.preprocess):
      raw showers → _build_data_dict → preprocess → add noise → tensor
    """

    def __init__(
        self,
        source: HDF5Source | MemmapSource,
        indices: np.ndarray,
        layer_boundaries: np.ndarray,
        condition_keys: list[str] = [],
        eps: float = 1e-10,
        u0up_cut: float = 7.0,
        u0low_cut: float = 0.0,
        rew: float = 1.0,
        dep_cut: float = 1e10,
        width_noise: float = 0.0,
        num_noise_doses: int = 1,
    ):
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.layer_boundaries = layer_boundaries
        self.eps = eps
        self.u0up_cut = u0up_cut
        self.u0low_cut = u0low_cut
        self.rew = rew
        self.dep_cut = dep_cut
        self.width_noise = width_noise
        self.num_noise_doses = num_noise_doses
        self.condition_keys = condition_keys
    def __len__(self) -> int:
        return int(self.indices.shape[0])

    # ------------------------------------------------------------------
    #  Per-element (DataLoader fallback — not the fast path)
    # ------------------------------------------------------------------

    def __getitem__(self, index: int):
        idx = np.array([index])
        data = self._get_numpy_batch(idx)
        return {
            "x": torch.from_numpy(data["x"]).to(dtype),
            "e": torch.from_numpy(data["e"]).to(dtype),
            "c": torch.from_numpy(data["c"]).to(dtype),
        }

    def __getitems__(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        data = self._get_numpy_batch(idx)
        return [
            {
                "x": torch.from_numpy(data["x"][i]).to(dtype),
                "e": torch.from_numpy(data["e"][i]).to(dtype),
                "c": torch.from_numpy(data["c"][i]).to(dtype),
            }
            for i in range(len(idx))
        ]

    # ------------------------------------------------------------------
    #  Core preprocessing — the same as legacy data_util pipeline
    # ------------------------------------------------------------------

    def _get_numpy_batch(
        self, local_indices: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Load raw data, preprocess, add noise — all vectorised."""
        source_indices = local_indices
        if isinstance(self.source, HDF5Source):
            source_indices = self.indices[local_indices]
        data_dict = self.source.read_rows(source_indices, condition_keys=self.condition_keys)
        showers, energies = data_dict["showers"], data_dict["energies"]
        conditions = data_dict["conditions"]

        # 3-D LEMURS (N, R, Phi, Z) → flat (N, cells); no-op for flat input.
        # Must precede _build_data_dict, which slices the last axis.
        showers = self.source.truth_format.flatten_showers(showers)

        # Build data dict (matches legacy load_data pattern)
        # data = {"energy": incident energy in GeV, "layer_i": layer_i in GeV}
        data = data_util._build_data_dict(showers, energies, self.layer_boundaries)

        # Legacy preprocessing
        x, c = data_util.preprocess(
            data,
            self.layer_boundaries,
            self.eps,
            u0up_cut=self.u0up_cut,
            u0low_cut=self.u0low_cut,
            rew=self.rew,
            dep_cut=self.dep_cut,
        )

        # Convert to float32 tensors for noise + output
        x = x.astype(np.float32, copy=False)
        c = c.astype(np.float32, copy=False)
        conditions = conditions.astype(np.float32, copy=False)

        # Add noise (matches legacy MyDataLoader).  ``x`` is freshly allocated
        # by ``preprocess``, so the dose can be added in place; the float32 draw
        # is ~35% cheaper than the legacy float64 one.
        if self.width_noise > 0:
            for _ in range(self.num_noise_doses):
                x = data_util.add_noise(
                    x, self.width_noise, copy=False, draw_dtype=np.float32
                )
        # output preprocessed showers with extra dimensions 
        # and incident energy in GeV as condition
        return {
            "x": x,
            "e": c,
            "c": conditions,
        }

class RawShowerDataset(CaloINNDataset):
    """A dataset that provides raw shower data without any preprocessing."""
    def __init__(
        self,
        source: HDF5Source | MemmapSource,
        indices: np.ndarray,
        condition_keys: list[str] = []
    ):
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.condition_keys = condition_keys

    def _get_numpy_batch(
        self, local_indices: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Load raw data, preprocess, add noise — all vectorised."""
        source_indices = local_indices
        if isinstance(self.source, HDF5Source):
            source_indices = self.indices[local_indices]
        data_dict = self.source.read_rows(source_indices, condition_keys=self.condition_keys)
        showers, energies, conditions = data_dict["showers"], data_dict["energies"], data_dict["conditions"]
        # showers, energies = self.source.read_rows(source_indices)

        # 3-D LEMURS (N, R, Phi, Z) → flat (N, cells); no-op for flat input.
        # Must precede _build_data_dict, which slices the last axis.
        showers = self.source.truth_format.flatten_showers(showers)

        # Convert to float32 tensors for noise + output
        x = showers.astype(np.float32, copy=False)
        c = energies.reshape(-1, 1).astype(np.float32, copy=False)
        conditions = conditions.astype(np.float32, copy=False)

        return {
            "x": x,
            "e": c,
            "c": conditions,
        }

class ContrastiveRawShowerDataset(Dataset):
    def __init__(
        self,
        truth_source: HDF5Source | MemmapSource,
        gen_source: HDF5Source | MemmapSource,
        truth_indices: np.ndarray,
        gen_indices: np.ndarray,
        condition_keys: list[str] = []
    ):
        self.truth_source = truth_source
        self.gen_source = gen_source
        self.truth_indices = np.asarray(truth_indices, dtype=np.int64)
        self.gen_indices = np.asarray(gen_indices, dtype=np.int64)
        self.condition_keys = condition_keys

    def __len__(self) -> int:
        return min(len(self.truth_indices), len(self.gen_indices))

    def __getitems__(self, indices):
        indices = [np.asarray(idx, dtype=np.int64) for idx in indices]
        data = self._get_numpy_batch(indices)
        return [
            {
                "x": torch.from_numpy(data["x"][i]).to(dtype),
                "e": torch.from_numpy(data["e"][i]).to(dtype),
                "c": torch.from_numpy(data["c"][i]).to(dtype),
                "y": torch.from_numpy(data["y"][i]).to(dtype)
            }
            for i in range(len(data["x"]))
        ]

    def _get_numpy_batch(
        self, local_indices: list[np.ndarray]
    ) -> dict[str, np.ndarray | torch.Tensor]:
        """Load raw data, preprocess, add noise — all vectorised."""

        if isinstance(self.truth_source, HDF5Source):
            _local_indices = local_indices[0]
            _local_indices = _local_indices[_local_indices < len(self.truth_indices)]
            truth_source_indices = self.truth_indices[_local_indices]
        if isinstance(self.gen_source, HDF5Source):
            _local_indices = local_indices[1]
            _local_indices = _local_indices[_local_indices < len(self.gen_indices)]
            gen_source_indices = self.gen_indices[_local_indices]
        
        truth_dict = self.truth_source.read_rows(truth_source_indices, condition_keys=self.condition_keys)
        gen_dict = self.gen_source.read_rows(gen_source_indices, condition_keys=self.condition_keys)
        truth_showers, truth_energies, truth_conditions = truth_dict["showers"], truth_dict["energies"], truth_dict["conditions"]
        gen_showers, gen_energies, gen_conditions = gen_dict["showers"], gen_dict["energies"], gen_dict["conditions"]

        showers = np.concatenate([truth_showers, gen_showers], axis=0)
        energies = np.concatenate([truth_energies, gen_energies], axis=0)
        conditions = np.concatenate([truth_conditions, gen_conditions], axis=0)

        # 3-D LEMURS (N, R, Phi, Z) → flat (N, cells); no-op for flat input.
        # Must precede _build_data_dict, which slices the last axis.
        showers = self.truth_source.truth_format.flatten_showers(showers)

        # Convert to float32 tensors for noise + output
        x = showers.astype(np.float32, copy=False)
        en = energies.reshape(-1, 1).astype(np.float32, copy=False)
        cond = conditions.astype(np.float32, copy=False)
        y = np.concatenate([np.ones(len(truth_showers)), np.zeros(len(gen_showers))], axis=0).reshape(-1, 1).astype(np.float32, copy=False)

        return {
            "x": x,
            "e": en,
            "c": cond,
            "y": y,
        }