"""MDMA point-cloud data statistics.

Fits the constants used by the MDMA pure point-cloud pipeline:

* Box-Cox energy transform constants (``boxcox_lambda``, ``energy_mean``,
  ``energy_scale``) from hit energies above the threshold;
* empirical hit-count table ``p(n | log E)``;
* coordinate occupancy histograms used for the publication's linear-density
  de-quantization (``z_counts``, ``alpha_counts``, ``r_counts``).

Fitted statistics are content-addressed and cached as
``mdma_stats_<key>.npz``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import PowerTransformer

GRID = (9, 16, 45)
CONDITION_KEYS = ("incident_theta", "incident_phi")
THRESHOLD_MEV = 0.015
HIT_COUNT_BINS = 40
FIT_VERSION = 1

_STATS_KEYS = frozenset(
    {
        "boxcox_lambda",
        "energy_mean",
        "energy_scale",
        "avg_hit_count",
        "n_fit",
        "fit_version",
        "hc_edges",
        "hc_starts",
        "hc_values",
        "z_counts",
        "alpha_counts",
        "r_counts",
    }
)


class _BadFitVersion(Exception):
    def __init__(self, version: int) -> None:
        super().__init__(str(version))
        self.version = version


def _as_numpy_energy(energy) -> np.ndarray:
    """Convert numpy / torch energies to a flat float64 numpy array."""
    if hasattr(energy, "detach"):
        energy = energy.detach().cpu().numpy()
    arr = np.asarray(energy, dtype=np.float64).reshape(-1)
    if arr.size and (not np.all(np.isfinite(arr)) or np.any(arr <= 0.0)):
        raise ValueError("energies must be finite and > 0")
    return arr


@dataclass(frozen=True)
class HitCountTable:
    """Empirical hit-count distribution conditioned on log incident energy."""

    edges: np.ndarray  # (K + 1,) float64, log-energy bin edges
    starts: np.ndarray  # (K + 1,) int64, offsets into values
    values: np.ndarray  # (N,) int64, sorted hit counts per bin

    @property
    def n_bins(self) -> int:
        return int(self.edges.size - 1)

    @classmethod
    def fit(cls, energy, hit_counts, n_bins: int = HIT_COUNT_BINS) -> "HitCountTable":
        energies = _as_numpy_energy(energy)
        counts = np.asarray(hit_counts, dtype=np.int64).reshape(-1)
        if energies.size == 0 or counts.size == 0:
            raise ValueError("HitCountTable.fit: empty fit set")
        if energies.size != counts.size:
            raise ValueError(
                f"HitCountTable.fit: energy/hit_counts length mismatch "
                f"({energies.size} vs {counts.size})"
            )
        n_bins = int(n_bins)
        if n_bins < 1:
            raise ValueError("HitCountTable.fit: n_bins must be >= 1")
        if counts.min() < 1:
            raise ValueError("hit_counts must be >= 1")

        log_e = np.log(energies)
        edges = np.quantile(log_e, np.linspace(0.0, 1.0, n_bins + 1)).astype(np.float64)
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        idx = np.clip(
            np.searchsorted(edges, log_e, side="right") - 1, 0, n_bins - 1
        )

        sorted_bins: list[np.ndarray] = []
        starts = np.empty(n_bins + 1, dtype=np.int64)
        starts[0] = 0
        for k in range(n_bins):
            vals = counts[idx == k]
            if vals.size == 0:
                raise ValueError("need at least n_bins distinct energies")
            sorted_bins.append(np.sort(vals))
            starts[k + 1] = starts[k] + vals.size
        values = np.concatenate(sorted_bins).astype(np.int64, copy=False)
        return cls(
            edges=edges,
            starts=starts.astype(np.int64, copy=False),
            values=values,
        )

    def sample(self, energy, rng=None) -> np.ndarray:
        energies = _as_numpy_energy(energy)
        rng = np.random.default_rng() if rng is None else rng
        idx = np.clip(
            np.searchsorted(self.edges, np.log(energies), side="right") - 1,
            0,
            self.n_bins - 1,
        )
        out = np.zeros(energies.size, dtype=np.int64)
        for k in range(self.n_bins):
            mask = idx == k
            n_draw = int(mask.sum())
            if n_draw == 0:
                continue
            start = int(self.starts[k])
            count = int(self.starts[k + 1] - start)
            if count <= 0:
                raise ValueError(f"HitCountTable bin {k} is empty")
            u = rng.random(n_draw)
            picks = np.minimum((u * count).astype(np.int64), count - 1)
            out[mask] = self.values[start + picks]
        return out


@dataclass(frozen=True)
class MDMAStats:
    """Fitted MDMA preprocessing statistics."""

    boxcox_lambda: float
    energy_mean: float
    energy_scale: float
    avg_hit_count: float
    n_fit: int
    hit_counts: HitCountTable
    z_counts: np.ndarray
    alpha_counts: np.ndarray
    r_counts: np.ndarray

    def save(self, path: str) -> None:
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as handle:
            np.savez(
                handle,
                boxcox_lambda=np.float64(self.boxcox_lambda),
                energy_mean=np.float64(self.energy_mean),
                energy_scale=np.float64(self.energy_scale),
                avg_hit_count=np.float64(self.avg_hit_count),
                n_fit=np.int64(self.n_fit),
                fit_version=np.int64(FIT_VERSION),
                hc_edges=np.asarray(self.hit_counts.edges, dtype=np.float64),
                hc_starts=np.asarray(self.hit_counts.starts, dtype=np.int64),
                hc_values=np.asarray(self.hit_counts.values, dtype=np.int64),
                z_counts=np.asarray(self.z_counts, dtype=np.int64),
                alpha_counts=np.asarray(self.alpha_counts, dtype=np.int64),
                r_counts=np.asarray(self.r_counts, dtype=np.int64),
            )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "MDMAStats":
        try:
            with np.load(path, allow_pickle=False) as archive:
                files = set(archive.files)
                if "fit_version" in files:
                    raw_version = np.asarray(archive["fit_version"])
                    if raw_version.size != 1:
                        raise ValueError("fit_version must be a scalar")
                    version = int(raw_version.reshape(-1)[0])
                    if version != FIT_VERSION:
                        raise _BadFitVersion(version)
                missing = _STATS_KEYS - files
                if missing:
                    raise ValueError(f"missing keys {sorted(missing)}")
                extra = files - _STATS_KEYS
                if extra:
                    raise ValueError(f"unexpected keys {sorted(extra)}")

                def scalar(name: str) -> float:
                    arr = np.asarray(archive[name], dtype=np.float64)
                    if arr.size != 1:
                        raise ValueError(f"{name} must be a scalar")
                    return float(arr.reshape(-1)[0])

                boxcox_lambda = scalar("boxcox_lambda")
                energy_mean = scalar("energy_mean")
                energy_scale = scalar("energy_scale")
                avg_hit_count = scalar("avg_hit_count")
                raw_n_fit = scalar("n_fit")
                if not np.isfinite(raw_n_fit) or raw_n_fit != int(raw_n_fit):
                    raise ValueError(f"n_fit must be an integer, got {raw_n_fit}")
                n_fit = int(raw_n_fit)

                if not (
                    np.isfinite(boxcox_lambda)
                    and np.isfinite(energy_mean)
                    and np.isfinite(energy_scale)
                    and np.isfinite(avg_hit_count)
                ):
                    raise ValueError("non-finite scalar statistics")
                if energy_scale <= 0.0:
                    raise ValueError(f"energy_scale must be > 0, got {energy_scale}")
                if avg_hit_count < 1.0:
                    raise ValueError(f"avg_hit_count must be >= 1, got {avg_hit_count}")
                if n_fit < 1:
                    raise ValueError(f"n_fit must be >= 1, got {n_fit}")

                edges = np.asarray(archive["hc_edges"], dtype=np.float64)
                if edges.ndim != 1 or edges.size < 2:
                    raise ValueError("hc_edges must be 1-D with at least 2 entries")
                if not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0.0):
                    raise ValueError("hc_edges must be finite and strictly increasing")

                def integer_array(name: str) -> np.ndarray:
                    raw = np.asarray(archive[name])
                    if raw.dtype.kind not in ("i", "u"):
                        raise ValueError(f"{name} must have an integer dtype")
                    return raw.astype(np.int64)

                starts = integer_array("hc_starts")
                values = integer_array("hc_values")
                if starts.ndim != 1 or starts.size != edges.size:
                    raise ValueError("hc_starts must have length len(hc_edges)")
                if starts[0] != 0 or np.any(np.diff(starts) < 0):
                    raise ValueError("hc_starts must be monotonic and start at 0")
                if values.ndim != 1 or values.size == 0:
                    raise ValueError("hc_values must be a non-empty 1-D array")
                if int(starts[-1]) != values.size:
                    raise ValueError("hc_starts[-1] must equal len(hc_values)")
                if int(values.min()) < 1:
                    raise ValueError("hc_values must be >= 1")

                def counts(name: str, size: int) -> np.ndarray:
                    arr = integer_array(name)
                    if arr.shape != (size,):
                        raise ValueError(
                            f"{name} must have shape ({size},), got {arr.shape}"
                        )
                    if np.any(arr < 0):
                        raise ValueError(f"{name} must be non-negative")
                    if int(arr.sum()) <= 0:
                        raise ValueError(f"{name} must have a positive total")
                    return arr

                z_counts = counts("z_counts", GRID[2])
                alpha_counts = counts("alpha_counts", GRID[1])
                r_counts = counts("r_counts", GRID[0])

                table = HitCountTable(edges=edges, starts=starts, values=values)
                return cls(
                    boxcox_lambda=boxcox_lambda,
                    energy_mean=energy_mean,
                    energy_scale=energy_scale,
                    avg_hit_count=avg_hit_count,
                    n_fit=n_fit,
                    hit_counts=table,
                    z_counts=z_counts,
                    alpha_counts=alpha_counts,
                    r_counts=r_counts,
                )
        except _BadFitVersion as exc:
            raise ValueError(
                f"MDMA stats cache at {path} has fit_version={exc.version}, "
                f"expected {FIT_VERSION}; delete it"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - re-raised with the path
            raise ValueError(f"corrupt MDMA stats cache at {path}: {exc}") from exc

    def sample_hit_count(self, energy, rng=None) -> np.ndarray:
        return self.hit_counts.sample(energy, rng=rng)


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


def stats_cache_key(source, n_fit: int, threshold_mev: float, n_bins: int) -> str:
    """Hash of everything that determines the fitted statistics."""
    payload = {
        "v": FIT_VERSION,
        **_source_identity(source),
        "n_fit": int(n_fit),
        "threshold_mev": float(threshold_mev),
        "n_bins": int(n_bins),
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def fit_stats(
    source,
    source_indices,
    chunk: int = 4096,
    threshold_mev: float = THRESHOLD_MEV,
    n_bins: int = HIT_COUNT_BINS,
    energy_hit_cap: int = 2_000_000,
) -> MDMAStats:
    """Fit MDMA statistics over ``source_indices`` (deterministic file order)."""
    indices = np.asarray(source_indices, dtype=np.int64).reshape(-1)
    if indices.size == 0:
        raise ValueError("fit_stats: empty fit set")
    if int(indices.min()) < 0 or int(indices.max()) >= len(source):
        raise ValueError(
            f"fit_stats: index out of range for a source of length {len(source)} "
            f"(min={int(indices.min())}, max={int(indices.max())})"
        )

    r_counts = np.zeros(GRID[0], dtype=np.int64)
    alpha_counts = np.zeros(GRID[1], dtype=np.int64)
    z_counts = np.zeros(GRID[2], dtype=np.int64)
    energies_chunks: list[np.ndarray] = []
    hit_count_chunks: list[np.ndarray] = []
    hit_energy_chunks: list[np.ndarray] = []
    n_hit_energies = 0
    cap = int(energy_hit_cap)

    for start in range(0, indices.size, chunk):
        rows = source.read_rows(indices[start:start + chunk], condition_keys=[])
        showers = np.asarray(rows["showers"])
        energies = np.asarray(rows["energies"], dtype=np.float64).reshape(-1)
        if showers.ndim != 4 or tuple(showers.shape[1:]) != GRID:
            raise ValueError(
                f"fit_stats: expected showers of shape (B, {GRID}) "
                f"got {showers.shape}"
            )
        if showers.shape[0] != energies.size:
            raise ValueError(
                f"fit_stats: showers/energies batch mismatch "
                f"({showers.shape[0]} vs {energies.size})"
            )
        if not np.all(np.isfinite(energies)) or np.any(energies <= 0.0):
            raise ValueError("fit_stats: energies must be finite and > 0")

        hits = showers > threshold_mev
        n_chunk = hits.sum(axis=(1, 2, 3), dtype=np.int64).astype(np.int64)
        z_counts += hits.sum(axis=(0, 1, 2), dtype=np.int64)
        alpha_counts += hits.sum(axis=(0, 1, 3), dtype=np.int64)
        r_counts += hits.sum(axis=(0, 2, 3), dtype=np.int64)

        energies_chunks.append(energies)
        hit_count_chunks.append(n_chunk)

        if cap > n_hit_energies:
            flat_hits = np.asarray(showers[hits], dtype=np.float64).reshape(-1)
            remaining = cap - n_hit_energies
            if flat_hits.size:
                take = flat_hits[:remaining]
                hit_energy_chunks.append(take)
                n_hit_energies += take.size

    all_energies = np.concatenate(energies_chunks)
    all_hit_counts = np.concatenate(hit_count_chunks)
    if not hit_energy_chunks:
        raise ValueError(
            f"fit_stats: no hits above threshold {threshold_mev} MeV"
        )
    hit_energies = np.concatenate(hit_energy_chunks)

    transformer = PowerTransformer(method="box-cox", standardize=True)
    transformer.fit(hit_energies.reshape(-1, 1))
    boxcox_lambda = float(transformer.lambdas_[0])
    energy_mean = float(transformer._scaler.mean_[0])
    energy_scale = float(transformer._scaler.scale_[0])

    avg_hit_count = float(np.mean(all_hit_counts))
    table = HitCountTable.fit(all_energies, all_hit_counts, n_bins=n_bins)

    return MDMAStats(
        boxcox_lambda=boxcox_lambda,
        energy_mean=energy_mean,
        energy_scale=energy_scale,
        avg_hit_count=avg_hit_count,
        n_fit=int(indices.size),
        hit_counts=table,
        z_counts=z_counts,
        alpha_counts=alpha_counts,
        r_counts=r_counts,
    )


def load_or_fit_stats(
    source,
    source_indices,
    cache_dir: str | None = None,
    chunk: int = 4096,
    threshold_mev: float = THRESHOLD_MEV,
    n_bins: int = HIT_COUNT_BINS,
) -> MDMAStats:
    """Fit once per (source, fit window, settings) and reuse via cache.

    A cache hit is returned verbatim; a corrupt or version-mismatched cache
    raises rather than silently refitting.
    """
    indices = np.asarray(source_indices, dtype=np.int64).reshape(-1)
    if not cache_dir:
        return fit_stats(
            source, indices, chunk=chunk, threshold_mev=threshold_mev, n_bins=n_bins
        )

    os.makedirs(cache_dir, exist_ok=True)
    key = stats_cache_key(source, indices.size, threshold_mev, n_bins)
    path = os.path.join(cache_dir, f"mdma_stats_{key}.npz")
    if os.path.exists(path):
        return MDMAStats.load(path)
    stats = fit_stats(
        source, indices, chunk=chunk, threshold_mev=threshold_mev, n_bins=n_bins
    )
    stats.save(path)
    return stats
