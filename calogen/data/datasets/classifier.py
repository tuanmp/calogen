"""Classifier-input datasets over raw shower HDF5 files.

The classifier trained by ``caloxtreme_clf`` consumes the *physical*
representation built from raw showers, not the generator's internal vectors:

``[log1p(X / E_inc) | E_inc[GeV] | XML high-level features]``

:class:`ShowerClassifierDataset` reads arbitrary HDF5 row subsets (LEMURS or
CaloChallenge layout, via :class:`calogen.data.sources.HDF5Source`), applies
the shared converter, and labels the rows.  Several ``(source, indices,
label)`` groups can be concatenated in one dataset so a single DataLoader can
shuffle generator and truth rows together.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from calogen.data.sources import HDF5Source
from calogen.models.caloinn.features.convert import showers_to_classifier_input


class ShowerClassifierDataset(Dataset):
    """Map-style dataset yielding ``(classifier_input, c_gev, label)`` items.

    Parameters
    ----------
    groups
        ``(source, indices, label)`` triples.  ``source`` is an
        :class:`~calogen.data.sources.HDF5Source`, ``indices`` are row numbers
        in that file, and ``label`` is ``0.0`` for generated and ``1.0`` for
        truth showers.  Groups are concatenated in order.
    xml_path, particle
        Binning XML and particle name for the high-level features.
    log_transform, voxel_energy_cutoff
        Must match the classifier's training configuration.
    """

    def __init__(
        self,
        groups: Iterable[tuple[HDF5Source, np.ndarray, float]],
        *,
        xml_path: str,
        particle: str,
        log_transform: bool = False,
        voxel_energy_cutoff: float | None = None,
    ):
        self.groups = [
            (source, np.asarray(indices, dtype=np.int64), float(label))
            for source, indices, label in groups
        ]
        self.xml_path = xml_path
        self.particle = particle
        self.log_transform = log_transform
        self.voxel_energy_cutoff = voxel_energy_cutoff

        self._cumulative = np.cumsum([len(idx) for _, idx, _ in self.groups])
        self._length = int(self._cumulative[-1]) if len(self._cumulative) else 0

    def __len__(self) -> int:
        return self._length

    # ------------------------------------------------------------------
    #  Index mapping
    # ------------------------------------------------------------------

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("index out of range")
        group_idx = int(np.searchsorted(self._cumulative, index, side="right"))
        previous = 0 if group_idx == 0 else int(self._cumulative[group_idx - 1])
        return group_idx, index - previous

    # ------------------------------------------------------------------
    #  Preprocessing
    # ------------------------------------------------------------------

    def _preprocess(self, source: HDF5Source, source_indices: np.ndarray):
        showers, energies = source.read_rows(source_indices)
        showers = source.truth_format.flatten_showers(showers)
        energies = source.truth_format.format_energy(energies).reshape(-1)

        X = showers_to_classifier_input(
            showers,
            energies,
            xml_path=self.xml_path,
            particle=self.particle,
            log_transform=self.log_transform,
            voxel_energy_cutoff=self.voxel_energy_cutoff,
        )
        # Same column as ``X[:, cells]`` (float64 divide, cast back to float32).
        c_gev = (energies.astype(np.float64) / 1.0e3).astype(np.float32).reshape(-1, 1)
        return X, c_gev

    def get_numpy_batch(self, indices: Sequence[int]):
        """Return ``(X, c_gev, y)`` for the requested global indices."""
        requested = np.asarray(indices, dtype=np.int64)
        if requested.size == 0:
            return (
                np.empty((0, 0), dtype=np.float32),
                np.empty((0, 1), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        group_idx = np.searchsorted(self._cumulative, requested, side="right")
        X_out = c_out = y_out = None
        for idx in np.unique(group_idx):
            positions = np.flatnonzero(group_idx == idx)
            previous = 0 if idx == 0 else int(self._cumulative[idx - 1])
            source, source_indices, label = self.groups[idx]
            local = requested[positions] - previous

            X, c = self._preprocess(source, source_indices[local])
            if X_out is None:
                X_out = np.empty((requested.size, X.shape[1]), dtype=np.float32)
                c_out = np.empty((requested.size, 1), dtype=np.float32)
                y_out = np.empty((requested.size,), dtype=np.float32)
            X_out[positions] = X
            c_out[positions] = c
            y_out[positions] = label

        assert X_out is not None and c_out is not None and y_out is not None
        return X_out, c_out, y_out

    # ------------------------------------------------------------------
    #  Dataset protocol
    # ------------------------------------------------------------------

    def __getitem__(self, index: int):
        group_idx, local = self._locate(int(index))
        source, source_indices, label = self.groups[group_idx]
        X, c = self._preprocess(source, source_indices[[local]])
        return (
            torch.from_numpy(X[0]),
            torch.from_numpy(c[0]),
            torch.tensor(label, dtype=torch.float32),
        )

    def __getitems__(self, indices):
        X, c, y = self.get_numpy_batch(indices)
        X_t, c_t, y_t = torch.from_numpy(X), torch.from_numpy(c), torch.from_numpy(y)
        return [(X_t[i], c_t[i], y_t[i]) for i in range(len(indices))]
