import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.utilities import rank_zero_info

from calogen.core.xml_handler import XMLHandler
from calogen.data.data_util import truth_formats

from ..datasets.caloinn import (
    CaloINNDataset,
    ContrastiveRawShowerDataset,
    RawShowerDataset,
)
from ..sources import HDF5Source, MemmapSource
from .base_datamodule import BaseDataModule
from .memmap_mixin import MemmapMixin


class CaloINNDataModule(BaseDataModule, MemmapMixin):
    """Lightning DataModule backed by map-style HDF5 datasets.

    Multi-worker DataLoader over raw HDF5 rows; preprocessing and noise
    happen on the fly in workers.  With ``cache_mode="memmap"`` the raw
    rows are written once to disk and memory-mapped afterwards.
    """

    def __init__(
        self,
        data_path: str,
        val_data_path: str,
        batch_size: int,
        xml_path: str,
        xml_ptype: str = "pion",
        dataset: str = "lemurs",
        val_frac: float = 0.01,
        eps: float = 1e-10,
        u0up_cut: float = 7.0,
        u0low_cut: float = 0.0,
        rew: float = 1.0,
        dep_cut: float = 1e10,
        width_noise: float = 0.0,
        shuffle: bool = True,
        num_workers: int = 0,
        predict_batch_size: int = 1000,
        cache_mode: str = "none",
        cache_dir: str = "",
        cache_chunk: int = 1024,
        predict_multiplier: int = 1,
        num_noise_doses: int = 1,
        condition_keys: list[str] = [],
        **kwargs,
    ):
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
        self.xml_path = xml_path
        self.xml_ptype = xml_ptype
        self.val_frac = val_frac
        self.eps = eps
        self.u0up_cut = u0up_cut
        self.u0low_cut = u0low_cut
        self.rew = rew
        self.dep_cut = dep_cut
        self.width_noise = width_noise
        self.cache_mode = cache_mode
        self.cache_dir = cache_dir or "/tmp/caloinn_cache"
        self.cache_chunk = cache_chunk
        self.num_noise_doses = num_noise_doses

        # Load layer boundaries once (shared across splits)
        xml_handler = XMLHandler(particle_name=xml_ptype, filename=xml_path)
        self.layer_boundaries = np.unique(xml_handler.GetBinEdges())
        self.dataset = dataset
        self.truth_format = truth_formats[dataset]  # set during setup() from source
        self.condition_keys = condition_keys    

        self.num_train_samples = 0
        # self.truth_format = TruthFormat.detect_from_file(self.data_path)  # set during setup() from source
    
    # ------------------------------------------------------------------
    #  Lightning DataModule interface
    # ------------------------------------------------------------------

    def setup(self, stage=None):

        # no compute filter indices. usee all
        source = HDF5Source(self.data_path, self.truth_format)

        train_valid = np.arange(len(source), dtype=np.int64)

        # One-time shuffle before split (matching legacy)
        if self.shuffle:
            rng = np.random.RandomState(42)
            train_valid = train_valid[rng.permutation(len(train_valid))]

        n_total = len(train_valid)
        n_val = int(n_total * self.val_frac)
        n_train = n_total - n_val

        self.num_train_samples = n_train

        train_indices = np.sort(train_valid[:n_train])
        val_indices = np.sort(train_valid[n_train:])

        # build train val sets
        print(f"📦 Building train/val dataset from {self.data_path}...")

        if self.cache_mode == "memmap":
            if not self._cache_exists("train"):
                self._write_memmap_cache("train", source, train_indices)
            if not self._cache_exists("val"):
                self._write_memmap_cache("val", source, val_indices)
            source.close()
            train_source = MemmapSource(self._cache_path("train"), source.truth_format)
            val_source = MemmapSource(self._cache_path("val"), source.truth_format)
        else:
            train_source = source
            val_source = source

        
        ds_kwargs = dict(
            layer_boundaries=self.layer_boundaries,
            condition_keys=self.condition_keys,
            eps=self.eps, 
            u0up_cut=self.u0up_cut,
            u0low_cut=self.u0low_cut, 
            rew=self.rew, 
            dep_cut=self.dep_cut,
            width_noise=self.width_noise, 
            num_noise_doses=self.num_noise_doses,
        )
        self._train_dataset = CaloINNDataset(
            source=train_source,
            indices=train_indices, 
            **ds_kwargs,
        )
        self._val_dataset = CaloINNDataset(
            source=val_source,
            indices=val_indices,
            **ds_kwargs,
        )

        # build test set
        print(f"📦 Building test/predict dataset from {self.val_data_path}...")
        # val_valid = self._compute_filter_indices(self.val_data_path)
        val_source = HDF5Source(self.val_data_path, self.truth_format)
        val_valid = np.arange(len(val_source), dtype=np.int64)
        self._test_dataset = CaloINNDataset(
            source=val_source,
            indices=val_valid,
            layer_boundaries=self.layer_boundaries,
            condition_keys=self.condition_keys,
            eps=self.eps,
            u0up_cut=self.u0up_cut,
            u0low_cut=self.u0low_cut,
            rew=self.rew,
            dep_cut=self.dep_cut,
            width_noise=self.width_noise,
            num_noise_doses=self.num_noise_doses,
        )

    

class RawShowerDataModule(BaseDataModule, MemmapMixin):

    def __init__(
        self,
        data_path: str,
        val_data_path: str,
        batch_size: int,
        val_frac: float = 0.01,
        shuffle: bool = True,
        num_workers: int = 0,
        predict_batch_size: int = 1000,
        cache_mode: str = "none",
        cache_dir: str = "",
        cache_chunk: int = 1024,
        predict_multiplier: int = 1,
        dataset     : str = "lemurs",
        condition_keys: list[str] = [],
        **kwargs,
    ):
        super().__init__(
            batch_size=batch_size,
            predict_batch_size=predict_batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            predict_multiplier=predict_multiplier,
        )

        self.data_path = data_path
        self.val_data_path = val_data_path
        self.batch_size = batch_size
        self.predict_batch_size = predict_batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.predict_multiplier = predict_multiplier
        self.cache_mode = cache_mode
        self.val_frac = val_frac
        self.cache_dir = cache_dir or "/tmp/caloinn_cache"
        self.cache_chunk = cache_chunk

        # Sampling helpers: the neural sampler consumes incident energies in
        # GeV, while this datamodule yields the raw MeV values.
        # self.truth_format = TruthFormat.detect_from_file(self.data_path)
        self.truth_format = truth_formats[dataset]
        self.condition_keys = condition_keys
        self.condition_scale = 1.0e-3

    def setup(self, stage=None):
    
        # no compute filter indices. usee all
        source = HDF5Source(self.data_path, self.truth_format)
    
        train_valid = np.arange(len(source), dtype=np.int64)
    
        # One-time shuffle before split (matching legacy)
        if self.shuffle:
            rng = np.random.RandomState(42)
            train_valid = train_valid[rng.permutation(len(train_valid))]
    
        n_total = len(train_valid)
        n_val = int(n_total * self.val_frac)
        n_train = n_total - n_val
    
        self.num_train_samples = n_train
    
        train_indices = np.sort(train_valid[:n_train])
        val_indices = np.sort(train_valid[n_train:])
    
        # build train val sets
        print(f"📦 Building train/val dataset from {self.data_path}...")

        if self.cache_mode == "memmap":
            if not self._cache_exists("train"):
                self._write_memmap_cache("train", source, train_indices)
            if not self._cache_exists("val"):
                self._write_memmap_cache("val", source, val_indices)
            source.close()
            train_source = MemmapSource(self._cache_path("train"), source.truth_format)
            val_source = MemmapSource(self._cache_path("val"), source.truth_format)
        else:
            train_source = source
            val_source = source
    
    
        self._train_dataset = RawShowerDataset(
            source=train_source,
            indices=train_indices, 
            condition_keys=self.condition_keys
        )
        self._val_dataset = RawShowerDataset(
            source=val_source,
            indices=val_indices,
            condition_keys=self.condition_keys
        )
    
        # build test set
        print(f"📦 Building test/predict dataset from {self.val_data_path}...")
        # val_valid = self._compute_filter_indices(self.val_data_path)
        val_source = HDF5Source(self.val_data_path, self.truth_format)
        val_valid = np.arange(len(val_source), dtype=np.int64)
        self._test_dataset = RawShowerDataset(
            source=val_source,
            indices=val_valid,
            condition_keys=self.condition_keys
        )

class MultiSourceSampler(torch.utils.data.BatchSampler):
    """A batch sampler that yields batches of tuples of indices from two datasets.

    This sampler is useful for contrastive learning, where each batch consists
    of pairs of samples from two different datasets (e.g., generated and truth
    showers). The two datasets are assumed to have the same length.
    """

    def __init__(self, indices: list[np.ndarray | torch.Tensor] , batch_size: int, shuffle: bool = True):
        dataset_lengths = [len(ds) for ds in indices]
        smallest_length = min(dataset_lengths)
        dataset_ratios = [length / smallest_length for length in dataset_lengths]
        self._smallest_length = smallest_length
        self._dataset_ratios = dataset_ratios
        self._dataset_lengths = dataset_lengths
        self._n_batches = smallest_length // batch_size
        self.batch_size = batch_size
        self.shuffle = shuffle


    def __iter__(self):
        indices = [np.arange(lengths) for lengths in self._dataset_lengths]

        if self.shuffle:
            for idx in indices:
                np.random.shuffle(idx)

        for batch in range(0, self._n_batches):
            idx_slices = [
                ( int(batch * self.batch_size * ratio), int((batch + 1) * self.batch_size * ratio) ) for ratio in self._dataset_ratios
            ]
            # idx_slices = [ (np.clip(start, 0, length - 1), np.clip(end, 0, length - 1)) for (start, end), length in zip(idx_slices, self._dataset_lengths)]
            out_indices = [
                idx[start : end] for idx, (start, end) in zip(indices, idx_slices)
            ]
            out_indices = [np.clip(idx, 0, length - 1) for idx, length in zip(out_indices, self._dataset_lengths)]
            yield out_indices


    def __len__(self):
        return self._smallest_length // self.batch_size

class ContrastiveRawShowerDataModule(BaseDataModule, MemmapMixin):

    def __init__(
        self,
        truth_data_path: str,
        gen_data_path: str,
        val_truth_data_path: str,
        val_gen_data_path: str,
        batch_size: int,
        val_frac: float = 0.01,
        shuffle: bool = False,
        num_workers: int = 0,
        predict_batch_size: int = 1000,
        predict_multiplier: int = 1,
        dataset     : str = "lemurs",
        condition_keys: list[str] = [],
        **kwargs,
    ):
        print(predict_batch_size)
        super().__init__(
            batch_size=batch_size,
            predict_batch_size=predict_batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            predict_multiplier=predict_multiplier,
        )

        self.truth_data_path = truth_data_path
        self.gen_data_path = gen_data_path
        self.val_truth_data_path = val_truth_data_path
        self.val_gen_data_path = val_gen_data_path
        self.val_frac = val_frac

        # Sampling helpers: the neural sampler consumes incident energies in
        # GeV, while this datamodule yields the raw MeV values.
        # self.truth_format = TruthFormat.detect_from_file(self.truth_data_path)
        self.truth_format = truth_formats[dataset]
        self.condition_keys = condition_keys
        self.condition_scale = 1.0e-3


    def setup(self, stage=None):
        
        # no compute filter indices. usee all
        truth_source = HDF5Source(self.truth_data_path, self.truth_format)
        gen_source = HDF5Source(self.gen_data_path, self.truth_format)
    
        truth_train_valid = np.arange(len(truth_source), dtype=np.int64)
        gen_train_valid = np.arange(len(gen_source), dtype=np.int64)
        # One-time shuffle before split (matching legacy)
        if self.shuffle:
            rng = np.random.RandomState(42)
            truth_train_valid = truth_train_valid[rng.permutation(len(truth_train_valid))]
            gen_train_valid = gen_train_valid[rng.permutation(len(gen_train_valid))]

    
        n_truth_total = len(truth_train_valid)
        n_truth_val = int(n_truth_total * self.val_frac)
        n_truth_train = n_truth_total - n_truth_val

        n_gen_total = len(gen_train_valid)
        n_gen_val = int(n_gen_total * self.val_frac)
        n_gen_train = n_gen_total - n_gen_val
    
        self.num_train_samples = n_truth_train + n_gen_train
    
        # train_indices = np.sort(train_valid[:n_train])
        # val_indices = np.sort(train_valid[n_train:])
    
        # build train val sets
        print(f"📦 Building train/val dataset from {self.truth_data_path} and {self.gen_data_path}...")

    
        self._train_dataset = ContrastiveRawShowerDataset(
            truth_source=truth_source,
            gen_source=gen_source,
            truth_indices=np.sort(truth_train_valid[:n_truth_train]), 
            gen_indices=np.sort(gen_train_valid[:n_gen_train]),
            condition_keys=self.condition_keys
        )
        self._train_sampler = MultiSourceSampler(
            indices=[self._train_dataset.truth_indices, self._train_dataset.gen_indices],
            batch_size=self.batch_size,
            shuffle=self.shuffle
        )
        rank_zero_info(f"Train dataset: {len(self._train_dataset.truth_indices)} truth samples, {len(self._train_dataset.gen_indices)} generated samples, {len(self._train_sampler)} batches of size {self.batch_size}.")
        
        self._val_dataset = ContrastiveRawShowerDataset(
            truth_source=truth_source,
            gen_source=gen_source,
            truth_indices=np.sort(truth_train_valid[n_truth_train:]),
            gen_indices=np.sort(gen_train_valid[n_gen_train:]),
            condition_keys=self.condition_keys
        )
        self._val_sampler = MultiSourceSampler(
            indices=[self._val_dataset.truth_indices, self._val_dataset.gen_indices],
            batch_size=self.batch_size,
            shuffle=False
        )
        rank_zero_info(f"Validation dataset: {len(self._val_dataset.truth_indices)} truth samples, {len(self._val_dataset.gen_indices)} generated samples, {len(self._val_sampler)} batches of size {self.batch_size}.")
        # build test set
        print(f"📦 Building test/predict dataset from {self.val_truth_data_path} and {self.val_gen_data_path}...")
        # val_valid = self._compute_filter_indices(self.val_data_path)
        # val_source = HDF5Source(self.val_truth_data_path)
        # val_valid = np.arange(len(val_source), dtype=np.int64)
        self._test_dataset = ContrastiveRawShowerDataset(
            truth_source=HDF5Source(self.val_truth_data_path, self.truth_format),
            gen_source=HDF5Source(self.val_gen_data_path, self.truth_format),
            condition_keys=self.condition_keys,
            truth_indices=np.arange(len(HDF5Source(self.val_truth_data_path, self.truth_format)), dtype=np.int64),
            gen_indices=np.arange(len(HDF5Source(self.val_gen_data_path, self.truth_format)), dtype=np.int64)
        )
        self._test_sampler = MultiSourceSampler(
            indices=[self._test_dataset.truth_indices, self._test_dataset.gen_indices],
            batch_size=self.predict_batch_size,
            shuffle=False
        )
        rank_zero_info(f"Test dataset: {len(self._test_dataset.truth_indices)} truth samples, {len(self._test_dataset.gen_indices)} generated samples, {len(self._test_sampler)} batches of size {self.predict_batch_size}.")

    def train_dataloader(self):

        return DataLoader(self._train_dataset, batch_sampler=self._train_sampler, num_workers=self.num_workers, pin_memory=True, persistent_workers=self.num_workers > 0)

    def val_dataloader(self):
        return DataLoader(self._val_dataset, batch_sampler=self._val_sampler, num_workers=self.num_workers, pin_memory=True, persistent_workers=self.num_workers > 0)

    def test_dataloader(self):
        return DataLoader(
            self._test_dataset,
            batch_sampler=self._test_sampler, num_workers=self.num_workers, pin_memory=True, persistent_workers=self.num_workers > 0,
        )

    def predict_dataloader(self):

        assert self._test_dataset is not None, (
            "Call setup('predict') before requesting predict_dataloader"
        )
        return [self.test_dataloader() for _ in range(self.predict_multiplier)]
        