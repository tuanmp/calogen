"""Lightning DataModule for the MDMA point-cloud data path."""

from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader
from torchmetrics.utilities import rank_zero_info

from calogen.data.data_util import truth_formats

from ..datasets.mdma import (
    CONDITION_KEYS,
    HIT_COUNT_BINS,
    THRESHOLD_MEV,
    CaloMDMADataset,
    MDMAPreprocess,
    load_or_fit_stats,
    mdma_collate,
)
from ..sources import HDF5Source, MemmapSource
from .base_datamodule import BaseDataModule
from .memmap_mixin import MemmapMixin


class CaloMDMADataModule(BaseDataModule, MemmapMixin):
    """MDMA point-cloud preprocessing for LEMURS.

    Fits statistics on the first ``fit_n`` rows of the training file (in file
    order, independent of the train/val split) and shares them across the
    train, val and test datasets.
    """

    def __init__(
        self,
        data_path: str,
        val_data_path: str,
        batch_size: int,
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
        fit_n: int = 100_000,
        fit_chunk: int = 4096,
        threshold_mev: float = THRESHOLD_MEV,
        hit_count_bins: int = HIT_COUNT_BINS,
        **kwargs,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            predict_batch_size=predict_batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            predict_multiplier=predict_multiplier,
        )
        self.save_hyperparameters(ignore=["kwargs"])

        self.data_path = data_path
        self.val_data_path = val_data_path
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
        self.threshold_mev = threshold_mev
        self.hit_count_bins = hit_count_bins

        self.stats = None
        self.num_train_samples = 0

    def setup(self, stage=None) -> None:
        truth_format = truth_formats[self.dataset]
        source = HDF5Source(self.data_path, truth_format)

        n_fit = int(min(self.fit_n, len(source)))
        self.stats = load_or_fit_stats(
            source,
            np.arange(n_fit, dtype=np.int64),
            cache_dir=self.stats_cache_dir or self.cache_dir or None,
            chunk=self.fit_chunk,
            threshold_mev=self.threshold_mev,
            n_bins=self.hit_count_bins,
        )
        rank_zero_info(
            f"[MDMA] stats from {n_fit} events: "
            f"lambda={self.stats.boxcox_lambda:.6f} "
            f"avg_hit_count={self.stats.avg_hit_count:.2f}"
        )
        preprocess = MDMAPreprocess(self.stats, threshold_mev=self.threshold_mev)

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
            f"[MDMA] {n_train} train / {n_val} val from {self.data_path}"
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

        self._train_dataset = CaloMDMADataset(
            train_source, train_indices, preprocess, self.condition_keys
        )
        self._val_dataset = CaloMDMADataset(
            val_source, val_indices, preprocess, self.condition_keys
        )

        test_source = HDF5Source(self.val_data_path, truth_format)
        self._test_dataset = CaloMDMADataset(
            test_source,
            np.arange(len(test_source), dtype=np.int64),
            preprocess,
            self.condition_keys,
        )

    def train_dataloader(self):
        return DataLoader(
            self._train_dataset,
            **self._dl_kwargs(shuffle=self.shuffle, collate_fn=mdma_collate),
        )

    def val_dataloader(self):
        return DataLoader(
            self._val_dataset,
            **self._dl_kwargs(shuffle=False, collate_fn=mdma_collate),
        )

    def test_dataloader(self):
        return DataLoader(
            self._test_dataset,
            **self._dl_kwargs(
                shuffle=False,
                batch_size=self.predict_batch_size,
                collate_fn=mdma_collate,
            ),
        )

    def predict_dataloader(self):
        assert self._test_dataset is not None, (
            "Call setup('predict') before requesting predict_dataloader"
        )
        return [
            DataLoader(
                self._test_dataset,
                **self._dl_kwargs(
                    shuffle=False,
                    batch_size=self.predict_batch_size,
                    collate_fn=mdma_collate,
                ),
            )
            for _ in range(self.predict_multiplier)
        ]
