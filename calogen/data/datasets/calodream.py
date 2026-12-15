"""CaloDREAM data path for LEMURS.

Reproduces the preprocessing in ``vit4hep@bad2e38``
(``experiments/lemurs/transforms.py``) exactly:

    shape : NormalizeByElayer -> Logit -> GlobalStandardize -> PreprocessConds
    energy: NormalizeByElayer -> Logit -> StandardizeUs     -> PreprocessConds

No cuts and no noise are applied, matching the published setting.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from vit4hep.experiments.lemurs.transforms import (
    LEMURSCutValues,
    LEMURSExclusiveLogitTransform,
    LEMURSGlobalStandardizeFromFile,
    LEMURSNormalizeByElayer,
    LEMURSPreprocessConds,
    LEMURSStandardizeUsFromFile,
)

from ..sources import HDF5Source

DELTA = 1.0e-6
EPS = 1.0e-10
# Bump when the fitting math changes: it is part of the cache key.
FIT_VERSION = 1
LOGIT_FLOOR = float(np.log(1.0 / DELTA - 1.0))  # 13.8155
COND_RANGES = ((1.0e3, 1.0e6), (0.87, 2.27), (-3.1416, 3.1416))
CONDITION_KEYS = ("incident_theta", "incident_phi")


# ── fitted statistics + content-addressed cache ─────────────────────────

@dataclass(frozen=True)
class CaloDREAMStats:
    """Preprocessing constants fitted from data.

    ``mean``/``std`` are one scalar for the shape stage; ``mean_u``/``std_u``
    are per-element (n_layers) for the energy stage.
    """

    mean: float
    std: float
    mean_u: np.ndarray
    std_u: np.ndarray
    n: int

    def save(self, path: str) -> None:
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as handle:
            np.savez(
                handle,
                mean=np.float64(self.mean),
                std=np.float64(self.std),
                mean_u=np.asarray(self.mean_u, dtype=np.float64),
                std_u=np.asarray(self.std_u, dtype=np.float64),
                n=np.int64(self.n),
                fit_version=np.int64(FIT_VERSION),
            )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CaloDREAMStats":
        try:
            with np.load(path) as archive:
                missing = {"mean", "std", "mean_u", "std_u", "n", "fit_version"} - set(archive.files)
                if missing:
                    raise ValueError(f"missing keys {sorted(missing)}")
                mean = float(archive["mean"])
                std = float(archive["std"])
                mean_u = np.asarray(archive["mean_u"], dtype=np.float64).ravel()
                std_u = np.asarray(archive["std_u"], dtype=np.float64).ravel()
                n = int(archive["n"])
                version = int(archive["fit_version"])
        except Exception as exc:  # noqa: BLE001 - re-raised with the path
            raise ValueError(f"corrupt CaloDREAM stats cache at {path}: {exc}") from exc
        if version != FIT_VERSION:
            raise ValueError(
                f"CaloDREAM stats cache at {path} has fit_version={version}, "
                f"expected {FIT_VERSION}; delete it"
            )
        if mean_u.shape != std_u.shape or mean_u.ndim != 1 or mean_u.size == 0:
            raise ValueError(f"CaloDREAM stats cache at {path} has inconsistent u stats")
        if not np.isfinite(mean) or std <= 0.0 or np.any(std_u <= 0.0):
            raise ValueError(f"CaloDREAM stats cache at {path} has degenerate statistics")
        return cls(mean=mean, std=std, mean_u=mean_u, std_u=std_u, n=n)


def _source_identity(source) -> dict:
    path = ""
    for attr in ("file_path", "meta_path"):
        if hasattr(source, attr):
            path = os.path.abspath(getattr(source, attr))
            break
    try:
        st = os.stat(path)
        size, mtime_ns = st.st_size, st.st_mtime_ns
    except OSError:
        size, mtime_ns = None, None
    return {"path": path, "size": size, "mtime_ns": mtime_ns}


def stats_cache_key(source, n_fit: int) -> str:
    """Hash of everything that determines the fitted numbers."""
    payload = {
        "v": FIT_VERSION,
        **_source_identity(source),
        "n_fit": int(n_fit),
        "delta": DELTA,
        "eps": EPS,
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def fit_stats(source, source_indices, chunk: int = 4096) -> CaloDREAMStats:
    """Fit ``mean``/``std`` and ``mean_u``/``std_u`` over ``source_indices``.

    Uses the upstream transform classes, so the normalisation, ``u`` and the
    logit are by construction identical to the reference implementation. Only
    the accumulation is ours (float64, chunked).
    """
    indices = np.asarray(source_indices, dtype=np.int64)
    if indices.size == 0:
        raise ValueError("fit_stats: empty fit set")
    if int(indices.max()) >= len(source):
        raise ValueError(
            f"fit_stats: index {int(indices.max())} out of range for a source "
            f"of length {len(source)}"
        )

    n_masked = 0
    sum_z = 0.0
    sum_z2 = 0.0
    n_events = 0
    sum_u = None
    sum_u2 = None

    for start in range(0, indices.size, chunk):
        rows = source.read_rows(indices[start:start + chunk], condition_keys=[])
        batch = {
            "showers": torch.from_numpy(
                np.ascontiguousarray(rows["showers"], dtype=np.float32)
            ).clone(),
            "incident_energy": torch.from_numpy(
                np.asarray(rows["energies"], dtype=np.float32)
            ).reshape(-1, 1).clone(),
        }
        data = LEMURSNormalizeByElayer()(batch)
        data = LEMURSExclusiveLogitTransform(delta=DELTA, rescale=True)(data)
        z = data["showers"]
        u = data["extra_dims"]

        if sum_u is None:
            sum_u = np.zeros(u.shape[1], dtype=np.float64)
            sum_u2 = np.zeros(u.shape[1], dtype=np.float64)
        elif u.shape[1] != sum_u.size:
            raise ValueError(
                f"inconsistent number of energy ratios: {u.shape[1]} vs {sum_u.size}"
            )

        # The global standardizer pools showers *and* energy ratios.
        pooled = torch.cat([z.reshape(-1), u.reshape(-1)])
        z_masked = pooled[pooled.abs() < LOGIT_FLOOR].double().cpu().numpy()
        n_masked += z_masked.size
        sum_z += float(z_masked.sum())
        sum_z2 += float((z_masked * z_masked).sum())

        u_np = u.double().cpu().numpy()
        n_events += u_np.shape[0]
        sum_u += u_np.sum(axis=0)
        sum_u2 += (u_np * u_np).sum(axis=0)

    mean = sum_z / n_masked
    var = max((sum_z2 - n_masked * mean * mean) / (n_masked - 1), 0.0)

    mean_u = sum_u / n_events
    var_u = np.maximum((sum_u2 - n_events * mean_u * mean_u) / (n_events - 1), 0.0)

    std = float(np.sqrt(var))
    std_u = np.sqrt(var_u)
    if not np.isfinite(mean) or std <= 0.0:
        raise ValueError(
            f"degenerate global statistics (mean={mean}, std={std}); "
            "the fit set is empty after the saturation mask"
        )
    if np.any(std_u <= 0.0):
        # A constant u column would standardize to 0/0 = NaN downstream.
        raise ValueError(
            "constant energy-ratio columns (std=0) at indices "
            f"{np.flatnonzero(std_u <= 0.0).tolist()}; "
            "the fit set is too uniform"
        )

    return CaloDREAMStats(
        mean=float(mean),
        std=std,
        mean_u=mean_u,
        std_u=std_u,
        n=int(n_masked),
    )


def load_or_fit_stats(source, source_indices, cache_dir: str | None = None,
                      chunk: int = 4096) -> CaloDREAMStats:
    """Fit once per (source, fit window, transform constants) and reuse.

    A cache hit is returned verbatim; a corrupt file raises rather than
    silently refitting.
    """
    indices = np.asarray(source_indices, dtype=np.int64)
    if not cache_dir:
        return fit_stats(source, indices, chunk=chunk)

    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(
        cache_dir, f"calodream_stats_{stats_cache_key(source, indices.size)}.npz"
    )
    if os.path.exists(path):
        return CaloDREAMStats.load(path)
    stats = fit_stats(source, indices, chunk=chunk)
    stats.save(path)
    return stats


# ── preprocessing ───────────────────────────────────────────────────────

def _global_standardizer(mean: float, std: float) -> LEMURSGlobalStandardizeFromFile:
    with tempfile.TemporaryDirectory() as empty:
        transform = LEMURSGlobalStandardizeFromFile(model_dir=empty)
    transform.mean = torch.as_tensor(float(mean), dtype=transform.dtype)
    transform.std = torch.as_tensor(float(std), dtype=transform.dtype)
    transform.written = True
    return transform


def _u_standardizer(mean_u: np.ndarray, std_u: np.ndarray) -> LEMURSStandardizeUsFromFile:
    with tempfile.TemporaryDirectory() as empty:
        transform = LEMURSStandardizeUsFromFile(n_us=int(mean_u.size), model_dir=empty)
    transform.mean_u = torch.as_tensor(np.asarray(mean_u), dtype=transform.dtype)
    transform.std_u = torch.as_tensor(np.asarray(std_u), dtype=transform.dtype)
    transform.written = True
    return transform


class CaloDREAMPreprocess:
    """Apply the CaloDREAM pipeline to one batch.

    ``__call__`` takes ``{"showers", "energy", "theta", "phi"}`` with
    ``energy``/``theta``/``phi`` shaped ``(B, 1)`` and returns ``{"x", "c"}``:
    ``x (B,9,16,45)``/``c (B,53)`` for ``stage="shape"`` and
    ``x (B,45)``/``c (B,3)`` for ``stage="energy"``.
    """

    def __init__(self, stage: str, stats: CaloDREAMStats,
                 label_vector=(0.0, 0.0, 0.0, 0.0, 1.0),
                 cond_ranges=COND_RANGES) -> None:
        if stage not in ("shape", "energy"):
            raise ValueError(f"stage must be 'shape' or 'energy', got {stage!r}")
        self.stage = stage
        self.stats = stats
        self.dtype = torch.get_default_dtype()
        self.label = torch.as_tensor(label_vector, dtype=self.dtype)

        self._normalize = LEMURSNormalizeByElayer()
        self._logit = LEMURSExclusiveLogitTransform(delta=DELTA, rescale=True)
        self._conds = LEMURSPreprocessConds(
            scale_E=cond_ranges[0], scale_theta=cond_ranges[1], scale_phi=cond_ranges[2]
        )
        self._standardize = (
            _global_standardizer(stats.mean, stats.std)
            if stage == "shape"
            else _u_standardizer(stats.mean_u, stats.std_u)
        )
        # Kept as tensors so `u_to_shape_space` is a plain affine.
        self._u_mean = torch.as_tensor(np.asarray(stats.mean_u), dtype=self.dtype)
        self._u_std = torch.as_tensor(np.asarray(stats.std_u), dtype=self.dtype)
        self._g_mean = torch.as_tensor(float(stats.mean), dtype=self.dtype)
        self._g_std = torch.as_tensor(float(stats.std), dtype=self.dtype)
        self._u0_cut = LEMURSCutValues(cut=1.0e-7)

    def __call__(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        data = {
            # NormalizeByElayer mutates in place; never touch the caller's tensor.
            "showers": batch["showers"].clone(),
            "incident_energy": batch["energy"],
            "incident_theta": batch["theta"],
            "incident_phi": batch["phi"],
        }
        data = self._normalize(data)
        data = self._logit(data)

        n_layers = self.stats.mean_u.size
        if data["extra_dims"].shape[1] != n_layers:
            raise ValueError(
                f"expected {n_layers} energy ratios, got "
                f"{data['extra_dims'].shape[1]}; incident_energy must be (B, 1)"
            )

        data = self._standardize(data)
        data = self._conds(data)
        u = data["extra_dims"]

        if self.stage == "energy":
            conditions = torch.cat(
                [data["incident_energy"], data["incident_theta"], data["incident_phi"]],
                dim=1,
            )
            return {"x": u, "c": conditions}

        conditions = torch.cat(
            [
                u,
                data["incident_energy"],
                data["incident_theta"],
                data["incident_phi"],
                self.label.to(u).expand(u.shape[0], -1),
            ],
            dim=1,
        )
        return {"x": data["showers"], "c": conditions}

    # -- inverse direction (sampling) -------------------------------------
    def u_to_shape_space(self, u_energy: torch.Tensor) -> torch.Tensor:
        """Re-express the energy net's ``u`` in the shape-net condition frame.

        Both encodings are affine in the same ``logit(u)``, so this is exact:

            u_shape = (u_energy * std_u + mean_u - mean_g) / std_g
        """
        u = u_energy.float()
        u_std = self._u_std.to(u)
        u_mean = self._u_mean.to(u)
        g_mean = self._g_mean.to(u)
        g_std = self._g_std.to(u)
        return (u * u_std + u_mean - g_mean) / g_std

    def inverse_x(
        self, x_enc: torch.Tensor, u_shape: torch.Tensor, energy: torch.Tensor
    ) -> torch.Tensor:
        """Invert the shape pipeline: encoded showers -> physical MeV.

        ``x_enc`` and ``u_shape`` are in the shape encoding (the model's output
        and its 45 condition columns); ``energy`` is incident energy in MeV.
        """
        if self.stage != "shape":
            raise ValueError("inverse_x requires stage='shape'")
        data = {
            "showers": x_enc.clone(),
            "extra_dims": u_shape.float().clone(),
            "incident_energy": energy.float(),
        }
        data = self._standardize(data, rev=True)
        data = self._logit(data, rev=True)
        data = self._u0_cut(data, rev=True)
        data = self._normalize(data, rev=True)
        return data["showers"]

    def u0_outside(self, u_shape: torch.Tensor) -> int:
        """Count rows whose first ratio is outside [0, 1] (no clamping)."""
        z0 = u_shape[:, 0] * self._g_std.to(u_shape) + self._g_mean.to(u_shape)
        return int(((z0 < -LOGIT_FLOOR) | (z0 > LOGIT_FLOOR)).sum())


# ── dataset ─────────────────────────────────────────────────────────────

def source_indices(source, split_indices: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Map local (split) indices to indices into the source.

    Mirrors ``CaloINNDataset``: an HDF5 source holds every row, so the split's
    index array is applied; a memmap source is already split-scoped.
    """
    local = np.asarray(local, dtype=np.int64)
    if isinstance(source, HDF5Source):
        return np.asarray(split_indices, dtype=np.int64)[local]
    return local


class CaloDREAMDataset(Dataset):
    """Raw LEMURS showers -> CaloDREAM-preprocessed batches.

    Returns ``{"x", "c"}`` per sample; the default collate turns a
    ``__getitems__`` list into a dict of stacked tensors.
    """

    def __init__(self, source, indices, preprocess: CaloDREAMPreprocess,
                 condition_keys=CONDITION_KEYS) -> None:
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.preprocess = preprocess
        self.condition_keys = list(condition_keys)
        if self.condition_keys != list(CONDITION_KEYS):
            raise ValueError(
                f"CaloDREAM requires condition_keys {list(CONDITION_KEYS)}, "
                f"got {self.condition_keys}"
            )

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        batch = self._get_batch(idx)
        return [{key: value[i] for key, value in batch.items()} for i in range(idx.size)]

    def _get_batch(self, local: np.ndarray) -> dict[str, torch.Tensor]:
        rows = self.source.read_rows(
            source_indices(self.source, self.indices, local),
            condition_keys=self.condition_keys,
        )
        # 3-D LEMURS (N, R, Phi, Z) is kept as is: CaloDREAM consumes the grid,
        # and flatten_showers would reorder it into CaloINN's layout.
        showers = torch.from_numpy(
            np.ascontiguousarray(rows["showers"], dtype=np.float32)
        ).clone()
        energy = torch.from_numpy(
            np.asarray(rows["energies"], dtype=np.float32)
        ).reshape(-1, 1).clone()
        conditions = np.asarray(rows["conditions"], dtype=np.float32)
        if conditions.ndim != 2 or conditions.shape[1] != len(CONDITION_KEYS):
            raise ValueError(
                f"expected {len(CONDITION_KEYS)} conditions, got shape {conditions.shape}"
            )

        out = self.preprocess(
            {
                "showers": showers,
                "energy": energy,
                "theta": torch.from_numpy(np.ascontiguousarray(conditions[:, 0:1])),
                "phi": torch.from_numpy(np.ascontiguousarray(conditions[:, 1:2])),
            }
        )

        # Ship the raw conditions under the truth file's own dataset names, so
        # downstream code (sampling, writing) never has to unpack or re-derive
        # them. Same rows, same order, same units as the source.
        truth_format = self.source.truth_format
        batch = {"x": out["x"], "c": out["c"]}
        batch[truth_format.energy_key] = energy.clone()
        for i, key in enumerate(self.condition_keys):
            batch[key] = torch.from_numpy(
                np.ascontiguousarray(conditions[:, i:i + 1])
            ).clone()
        return batch
