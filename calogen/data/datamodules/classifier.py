"""DataModule for shower-space classifiers trained on raw HDF5 showers.

Mirrors the ``caloxtreme_clf`` pipeline while reusing calogen's HDF5 sources
and classifier-input converter:

1. read raw ``showers`` + incident energies (LEMURS or CaloChallenge layout),
2. optional incident-energy filter,
3. deterministic train/val split (``shuffle=False`` holds out the tail),
4. on-the-fly ``[X_proc | E_inc | X_hlf]`` conversion in DataLoader workers.

``gen_data_path`` may be a pre-generated shower file (the caloxtreme setup) or
any other shower sample file; the classifier only sees the converter output.
"""

from __future__ import annotations

import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch.utils.data.sampler import Sampler

from calogen.data.sources import HDF5Source

from ..datasets.classifier import ShowerClassifierDataset
from .base_datamodule import BaseDataModule


class _InterleavedBatchSampler(Sampler[list[int]]):
    """Mix contiguous index ranges from several groups into each batch.

    With ``shuffle=False`` a plain sequential sampler would emit an all-
    generator batch followed by an all-truth batch (both classes are stored
    contiguously), which is useless for training.  This sampler draws a fixed
    share from every group per batch while keeping indices inside each group
    monotonic, so the HDF5 sequential-read fast path still applies.  Matches
    ``caloxtreme_clf``'s ``_InterleavedSequentialBatchSampler``.
    """

    def __init__(self, lengths: list[int], batch_size: int):
        self._lengths = [int(length) for length in lengths]
        self._batch_size = int(batch_size)
        self._total = sum(self._lengths)

    def __len__(self) -> int:
        return int(np.ceil(self._total / self._batch_size))

    def __iter__(self):
        starts = [0] + list(np.cumsum(self._lengths)[:-1])
        pointers = [0] * len(self._lengths)
        share = max(1, self._batch_size // len(self._lengths))

        while any(p < n for p, n in zip(pointers, self._lengths)):
            batch: list[int] = []
            for index, length in enumerate(self._lengths):
                take = min(share, length - pointers[index])
                batch.extend(range(starts[index] + pointers[index],
                                   starts[index] + pointers[index] + take))
                pointers[index] += take

            # Top up a ragged batch from whichever group still has rows.
            while len(batch) < self._batch_size:
                progressed = False
                for index, length in enumerate(self._lengths):
                    if len(batch) >= self._batch_size:
                        break
                    take = min(self._batch_size - len(batch),
                               length - pointers[index])
                    if take <= 0:
                        continue
                    batch.extend(range(starts[index] + pointers[index],
                                       starts[index] + pointers[index] + take))
                    pointers[index] += take
                    progressed = True
                if not progressed:
                    break

            if batch:
                yield batch


class ShowerClassifierDataModule(BaseDataModule):
    """Generator-vs-truth classifier over raw shower HDF5 files.

    Parameters
    ----------
    gen_data_path, truth_data_path, test_data_path
        HDF5 files with a ``showers`` dataset (and ``incident_energy`` or
        ``incident_energies``).  Train/val are built from the first two; the
        test split uses ``test_data_path``.
    xml_path, particle
        Binning XML and particle name for the high-level features.
    val_fraction
        Fraction held out for validation (from the tail when ``shuffle`` is
        false, matching ``sklearn.train_test_split(..., shuffle=False)``).
    min_energy
        Optional incident-energy cut in MeV (same unit as the files).
    voxel_energy_cutoff, log_transform
        Passed to the converter; must match the classifier checkpoint.
    split_seed
        Seed for the shuffled split.
    shuffle
        Shuffle both the split and the training DataLoader.
    """

    def __init__(
        self,
        gen_data_path: str,
        truth_data_path: str,
        test_data_path: str,
        xml_path: str,
        particle: str,
        val_fraction: float = 0.05,
        batch_size: int = 1024,
        split_seed: int = 42,
        shuffle: bool = True,
        min_energy: float | None = None,
        voxel_energy_cutoff: float | None = None,
        log_transform: bool = False,
        num_workers: int = 0,
        predict_batch_size: int = 1000,
        **kwargs,
    ):
        super().__init__(
            batch_size=batch_size,
            predict_batch_size=predict_batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
        )
        self.save_hyperparameters(ignore=["kwargs"])

        self.gen_data_path = gen_data_path
        self.truth_data_path = truth_data_path
        self.test_data_path = test_data_path
        self.xml_path = xml_path
        self.particle = particle
        self.val_fraction = val_fraction
        self.split_seed = split_seed
        self.min_energy = min_energy
        self.voxel_energy_cutoff = voxel_energy_cutoff
        self.log_transform = log_transform

        # Used by the samplers to write generated showers in the truth format.
        self.truth_format = HDF5Source(truth_data_path).truth_format

        self._split_indices: dict[str, dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------------
    #  Split construction
    # ------------------------------------------------------------------

    @staticmethod
    def _filter_indices_by_energy(
        source: HDF5Source, indices: np.ndarray, min_energy: float | None
    ) -> np.ndarray:
        if min_energy is None:
            return indices
        with h5py.File(source.file_path, "r") as handle:
            energies = np.asarray(
                handle[source.truth_format.energy_key][indices], dtype=np.float32
            ).reshape(-1)
        return indices[energies >= min_energy]

    def _build_split_indices(self) -> None:
        if self._split_indices:
            return

        gen_source = HDF5Source(self.gen_data_path)
        truth_source = HDF5Source(self.truth_data_path)
        test_source = HDF5Source(self.test_data_path)

        gen_indices = self._filter_indices_by_energy(
            gen_source, np.arange(len(gen_source)), self.min_energy
        )
        truth_indices = self._filter_indices_by_energy(
            truth_source, np.arange(len(truth_source)), self.min_energy
        )
        test_indices = self._filter_indices_by_energy(
            test_source, np.arange(len(test_source)), self.min_energy
        )

        gen_train, gen_val = train_test_split(
            gen_indices,
            test_size=self.val_fraction,
            random_state=self.split_seed,
            shuffle=self.shuffle,
        )
        truth_train, truth_val = train_test_split(
            truth_indices,
            test_size=self.val_fraction,
            random_state=self.split_seed,
            shuffle=self.shuffle,
        )

        self._split_indices = {
            "train": {"gen": gen_train, "truth": truth_train},
            "val": {"gen": gen_val, "truth": truth_val},
            "test": {"truth": test_indices},
        }
        self.num_train_samples = len(gen_train) + len(truth_train)

    def _dataset(
        self, split: str, sources: dict[str, HDF5Source]
    ) -> ShowerClassifierDataset:
        groups = [
            (sources[name], np.asarray(indices, dtype=np.int64),
             0.0 if name == "gen" else 1.0)
            for name, indices in self._split_indices[split].items()
        ]
        return ShowerClassifierDataset(
            groups,
            xml_path=self.xml_path,
            particle=self.particle,
            log_transform=self.log_transform,
            voxel_energy_cutoff=self.voxel_energy_cutoff,
        )

    # ------------------------------------------------------------------
    #  Lightning interface
    # ------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        self._build_split_indices()

        if stage in (None, "fit", "validate"):
            sources = {
                "gen": HDF5Source(self.gen_data_path),
                "truth": HDF5Source(self.truth_data_path),
            }
            self._train_dataset = self._dataset("train", sources)
            self._val_dataset = self._dataset("val", sources)

        if stage in (None, "test", "predict"):
            self._test_dataset = self._dataset(
                "test", {"truth": HDF5Source(self.test_data_path)}
            )

    def teardown(self, stage: str | None = None) -> None:
        for attr in ("_train_dataset", "_val_dataset", "_test_dataset"):
            ds = getattr(self, attr, None)
            for source, _, _ in getattr(ds, "groups", []):
                source.close()

    def train_dataloader(self):
        if self.shuffle or len(self._train_dataset.groups) < 2:
            return super().train_dataloader()

        sampler = _InterleavedBatchSampler(
            [len(indices) for _, indices, _ in self._train_dataset.groups],
            self.batch_size,
        )
        kwargs = self._dl_kwargs(shuffle=False)
        kwargs.pop("batch_size", None)
        kwargs.pop("shuffle", None)
        return DataLoader(self._train_dataset, batch_sampler=sampler, **kwargs)
