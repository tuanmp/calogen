"""Lightning DataModule for the CaloDREAM data path."""

from __future__ import annotations

import numpy as np
from torchmetrics.utilities import rank_zero_info

from calogen.data.data_util import truth_formats

from ..datasets.calodream import (
    CONDITION_KEYS,
    CaloDREAMDataset,
    CaloDREAMPreprocess,
    load_or_fit_stats,
)
from ..sources import HDF5Source, MemmapSource
from .base_datamodule import BaseDataModule
from .memmap_mixin import MemmapMixin


class CaloDREAMDataModule(BaseDataModule, MemmapMixin):
    """CaloDREAM preprocessing for LEMURS, one stage per module.

    ``stage="energy"`` yields ``u (B,45)`` with conditions ``(E, θ, φ)``;
    ``stage="shape"`` yields showers ``(B,9,16,45)`` with the full 53-vector.

    The fitted statistics come from the first ``fit_n`` rows of the training
    *file* (their fit window is the first file), independent of the train/val
    split, and are shared by every dataset built here.
    """

    def __init__(
        self,
        data_path: str,
        val_data_path: str,
        batch_size: int,
        stage: str = "shape",
        dataset: str = "lemurs",
        condition_keys: tuple[str, ...] = CONDITION_KEYS,
        val_frac: float = 0.01,
        shuffle: bool = True,
        num_workers: int = 0,
        predict_batch_size: int = 1000,
        predict_multiplier: int = 1,
        cache_mode: str = "none",
        cache_dir: str = "",
        cache_chunk: int = 1024,
        stats_cache_dir: str = "",
        fit_n: int = 99942,
        fit_chunk: int = 4096,
        label_vector: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 1.0),
        **kwargs,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            predict_batch_size=predict_batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            predict_multiplier=predict_multiplier,
        )
        if stage not in ("shape", "energy"):
            raise ValueError(f"stage must be 'shape' or 'energy', got {stage!r}")
        self.save_hyperparameters(ignore=["kwargs"])

        self.data_path = data_path
        self.val_data_path = val_data_path
        self.stage = stage
        self.dataset = dataset
        self.condition_keys = tuple(condition_keys)
        self.val_frac = val_frac
        self.shuffle = shuffle
        self.cache_mode = cache_mode
        self.cache_dir = cache_dir
        self.cache_chunk = cache_chunk
        self.stats_cache_dir = stats_cache_dir
        self.fit_n = fit_n
        self.fit_chunk = fit_chunk
        self.label_vector = tuple(label_vector)

        self.stats = None
        self.num_train_samples = 0

    def setup(self, stage=None) -> None:
        truth_format = truth_formats[self.dataset]
        source = HDF5Source(self.data_path, truth_format)

        # Fit on the first `fit_n` rows of the training file, in file order:
        # that is their window (the whole first file), not the split order.
        n_fit = int(min(self.fit_n, len(source)))
        self.stats = load_or_fit_stats(
            source,
            np.arange(n_fit, dtype=np.int64),
            cache_dir=self.stats_cache_dir or self.cache_dir or None,
            chunk=self.fit_chunk,
        )
        rank_zero_info(
            f"[CaloDREAM] stats from {n_fit} events: "
            f"mean={self.stats.mean:.6f} std={self.stats.std:.6f}"
        )
        preprocess = CaloDREAMPreprocess(
            self.stage, self.stats, label_vector=self.label_vector
        )

        indices = np.arange(len(source), dtype=np.int64)
        if self.shuffle:
            rng = np.random.RandomState(42)
            indices = indices[rng.permutation(indices.size)]
        n_val = int(indices.size * self.val_frac)
        n_train = indices.size - n_val
        if n_train <= 0:
            raise ValueError(
                f"empty train split: {indices.size} events, val_frac={self.val_frac}"
            )
        self.num_train_samples = n_train
        train_indices = np.sort(indices[:n_train])
        val_indices = np.sort(indices[n_train:])

        rank_zero_info(
            f"[CaloDREAM] {self.stage}: {n_train} train / {n_val} val from "
            f"{self.data_path}"
        )

        if self.cache_mode == "memmap":
            if not self._cache_exists("train"):
                self._write_memmap_cache("train", source, train_indices)
            if not self._cache_exists("val"):
                self._write_memmap_cache("val", source, val_indices)
            source.close()
            train_source = MemmapSource(self._cache_path("train"), truth_format)
            val_source = MemmapSource(self._cache_path("val"), truth_format)
        elif self.cache_mode == "none":
            train_source = val_source = source
        else:
            raise ValueError(
                f"cache_mode must be 'none' or 'memmap', got {self.cache_mode!r}"
            )

        self._train_dataset = CaloDREAMDataset(
            train_source, train_indices, preprocess, self.condition_keys
        )
        self._val_dataset = CaloDREAMDataset(
            val_source, val_indices, preprocess, self.condition_keys
        )

        test_source = HDF5Source(self.val_data_path, truth_format)
        self._test_dataset = CaloDREAMDataset(
            test_source,
            np.arange(len(test_source), dtype=np.int64),
            preprocess,
            self.condition_keys,
        )
