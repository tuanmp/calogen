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

import math

import numpy as np
import torch
from sklearn.preprocessing import PowerTransformer
from torch.utils.data import Dataset

from .calodream import source_indices

GRID = (9, 16, 45)
CONDITION_KEYS = ("incident_theta", "incident_phi")
THRESHOLD_MEV = 0.015
HIT_COUNT_BINS = 40
FIT_VERSION = 1
MAX_DECODE_ENERGY_MEV = 1.0e9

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


# ── preprocessing ───────────────────────────────────────────────────────


def _dq_linear(
    q: torch.Tensor, bins: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Invert the publication's linear-density de-quantization CDF.

    For bin ``k`` with training occupancy ``n_k`` and neighbour ``n_{k+1}``
    (the last bin reuses ``n_k``), the density is
    ``p(u) ∝ n_k + (n_{k+1} - n_k) u`` on ``u ∈ [0, 1)``.
    """
    counts = counts.to(dtype=torch.float64, device=q.device)
    idx = bins.long()
    n_k = counts[idx]
    n_next = counts[(idx + 1).clamp_max(counts.numel() - 1)]
    delta = n_next - n_k
    mean = 0.5 * (n_k + n_next)
    flat = delta.abs() < 1e-12
    denom = torch.where(flat, torch.ones_like(delta), delta)
    radicand = (n_k * n_k + 2.0 * delta * q * mean).clamp_min(0.0)
    u = (-n_k + torch.sqrt(radicand)) / denom
    return torch.where(flat, q, u).clamp(0.0, 1.0)


class MDMAPreprocess:
    """MDMA pure point-cloud preprocessing and inverse decoding.

    Feature order is ``[E_enc, z_norm, alpha_norm, r_norm]`` on the LEMURS
    ``(R, Phi, Z) = (9, 16, 45)`` grid.
    """

    def __init__(
        self,
        stats: MDMAStats,
        threshold_mev: float = THRESHOLD_MEV,
        jitter: bool = True,
    ) -> None:
        self.stats = stats
        self.threshold_mev = float(threshold_mev)
        self.jitter = bool(jitter)
        self._lam = float(stats.boxcox_lambda)
        self._mean = float(stats.energy_mean)
        self._scale = float(stats.energy_scale)

    # -- energy Box-Cox ---------------------------------------------------

    def encode_energy(self, e: torch.Tensor) -> torch.Tensor:
        if not isinstance(e, torch.Tensor):
            raise TypeError("encode_energy expects a torch.Tensor")
        dtype = e.dtype if e.is_floating_point() else torch.float32
        x = e.to(dtype=torch.float64)
        if abs(self._lam) < 1e-8:
            bc = torch.log(x)
        else:
            bc = (x.pow(self._lam) - 1.0) / self._lam
        z = (bc - self._mean) / self._scale
        return z.to(dtype=dtype)

    def decode_energy(self, z: torch.Tensor) -> torch.Tensor:
        if not isinstance(z, torch.Tensor):
            raise TypeError("decode_energy expects a torch.Tensor")
        dtype = z.dtype if z.is_floating_point() else torch.float32
        val = z.to(dtype=torch.float64) * self._scale + self._mean
        lam = self._lam
        cap = MAX_DECODE_ENERGY_MEV
        if abs(lam) < 1e-8:
            e = torch.exp(val.clamp(max=math.log(cap)))
        elif lam > 0.0:
            base = val * lam + 1.0
            e = torch.where(
                base > 0.0,
                base.clamp_min(0.0).pow(1.0 / lam),
                torch.zeros_like(base),
            )
        else:
            base = val * lam + 1.0
            e = torch.where(
                base > 0.0,
                base.clamp_min(1e-12).pow(1.0 / lam),
                torch.full_like(base, cap),
            )
        e = torch.nan_to_num(e, nan=0.0, posinf=cap, neginf=0.0)
        return e.clamp(0.0, cap).to(dtype=dtype)

    # -- conditions -------------------------------------------------------

    def encode_conditions(
        self,
        energy: torch.Tensor,
        theta: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        e = energy.reshape(-1).to(dtype=torch.float32)
        th = theta.reshape(-1).to(dtype=torch.float32)
        ph = phi.reshape(-1).to(dtype=torch.float32)
        if not (e.numel() == th.numel() == ph.numel()):
            raise ValueError("energy/theta/phi must have the same batch size")
        return torch.stack(
            [
                torch.log(e) - 10.0,
                (th - math.pi / 2.0) / 0.5,
                ph / math.pi,
            ],
            dim=1,
        ).float()

    def cond_vector(
        self,
        energy: torch.Tensor,
        theta: torch.Tensor,
        phi: torch.Tensor,
        hit_count: torch.Tensor,
    ) -> torch.Tensor:
        base = self.encode_conditions(energy, theta, phi)
        n = hit_count.reshape(-1).to(dtype=torch.float32, device=base.device)
        if n.numel() != base.shape[0]:
            raise ValueError("hit_count batch size mismatch")
        return torch.cat(
            [base, (n / float(self.stats.avg_hit_count)).reshape(-1, 1)], dim=1
        )

    # -- point cloud ------------------------------------------------------

    def to_point_cloud(self, showers: torch.Tensor) -> list[torch.Tensor]:
        if not isinstance(showers, torch.Tensor) or showers.ndim != 4:
            raise ValueError("showers must be a 4-D torch.Tensor (B, R, Phi, Z)")
        if tuple(showers.shape[1:]) != GRID:
            raise ValueError(
                f"showers must have grid {GRID}, got {tuple(showers.shape[1:])}"
            )
        device = showers.device
        z_counts = torch.as_tensor(self.stats.z_counts, dtype=torch.int64, device=device)
        r_counts = torch.as_tensor(self.stats.r_counts, dtype=torch.int64, device=device)

        out: list[torch.Tensor] = []
        for i in range(showers.shape[0]):
            event = showers[i]
            idx = torch.nonzero(event > self.threshold_mev, as_tuple=False)
            n = int(idx.shape[0])
            if n == 0:
                out.append(torch.zeros((0, 4), dtype=torch.float32, device=device))
                continue
            # idx columns are (r, phi_bin, z) for the LEMURS layout.
            r_bin = idx[:, 0]
            a_bin = idx[:, 1]
            z_bin = idx[:, 2]
            if self.jitter:
                q_z = torch.rand(n, dtype=torch.float64, device=device)
                q_a = torch.rand(n, dtype=torch.float64, device=device)
                q_r = torch.rand(n, dtype=torch.float64, device=device)
                u_z = _dq_linear(q_z, z_bin, z_counts)
                u_a = q_a  # alpha is kept uniform (upstream `if i != 1`)
                u_r = _dq_linear(q_r, r_bin, r_counts)
            else:
                u_z = torch.full((n,), 0.5, dtype=torch.float64, device=device)
                u_a = torch.full((n,), 0.5, dtype=torch.float64, device=device)
                u_r = torch.full((n,), 0.5, dtype=torch.float64, device=device)

            e_vals = event[r_bin, a_bin, z_bin]
            e_enc = self.encode_energy(e_vals).to(torch.float64)
            z_norm = (z_bin.to(torch.float64) + u_z) / float(GRID[2])
            a_norm = (a_bin.to(torch.float64) + u_a) / float(GRID[1])
            r_norm = (r_bin.to(torch.float64) + u_r) / float(GRID[0])
            pts = torch.stack([e_enc, z_norm, a_norm, r_norm], dim=1)
            out.append(pts.to(dtype=torch.float32))
        return out

    def points_to_showers(
        self, points: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not isinstance(points, torch.Tensor) or points.ndim != 3:
            raise ValueError("points must have shape (B, N, 4)")
        if points.shape[-1] != 4:
            raise ValueError(f"points last dim must be 4, got {points.shape[-1]}")
        batch, n_points, _ = points.shape
        device = points.device
        if mask is None:
            valid = torch.ones((batch, n_points), dtype=torch.bool, device=device)
        else:
            if not isinstance(mask, torch.Tensor) or mask.shape != (batch, n_points):
                raise ValueError(
                    f"mask must have shape {(batch, n_points)}, "
                    f"got {tuple(mask.shape) if isinstance(mask, torch.Tensor) else type(mask)}"
                )
            valid = ~mask.to(dtype=torch.bool, device=device)

        energy = self.decode_energy(points[..., 0]).clamp_min(0.0)
        energy = torch.where(valid, energy, torch.zeros_like(energy)).to(torch.float32)

        z_norm = points[..., 1].clamp(0.0, 1.0)
        a_norm = points[..., 2].clamp(0.0, 1.0)
        r_norm = points[..., 3].clamp(0.0, 1.0)
        z_bin = torch.floor(z_norm * GRID[2]).long().clamp(0, GRID[2] - 1)
        a_bin = torch.floor(a_norm * GRID[1]).long().clamp(0, GRID[1] - 1)
        r_bin = torch.floor(r_norm * GRID[0]).long().clamp(0, GRID[0] - 1)
        flat = r_bin * (GRID[1] * GRID[2]) + a_bin * GRID[2] + z_bin

        grid = torch.zeros(
            (batch, GRID[0] * GRID[1] * GRID[2]), dtype=torch.float32, device=device
        )
        grid.scatter_add_(1, flat, energy)
        return grid.reshape(batch, *GRID).to(torch.float32)

    # -- batch interface --------------------------------------------------

    def __call__(self, batch: dict[str, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        if not isinstance(batch, dict):
            raise ValueError("batch must be a dict")
        for key in ("showers", "energy", "theta", "phi"):
            if key not in batch:
                raise ValueError(f"batch is missing {key!r}")
            if not isinstance(batch[key], torch.Tensor):
                raise ValueError(f"batch[{key!r}] must be a torch.Tensor")
        showers = batch["showers"]
        if showers.ndim != 4 or tuple(showers.shape[1:]) != GRID:
            raise ValueError(
                f"showers must have shape (B, {GRID}), got {tuple(showers.shape)}"
            )
        b = int(showers.shape[0])
        flat: dict[str, torch.Tensor] = {}
        for key in ("energy", "theta", "phi"):
            value = batch[key].reshape(-1)
            if value.numel() != b:
                raise ValueError(
                    f"{key} must have batch size {b}, got {value.numel()}"
                )
            flat[key] = value

        pcs = self.to_point_cloud(showers)
        hit_counts = torch.tensor(
            [int(p.shape[0]) for p in pcs], dtype=torch.long, device=showers.device
        )
        conds = self.cond_vector(
            flat["energy"], flat["theta"], flat["phi"], hit_counts
        )
        samples: list[dict[str, torch.Tensor]] = []
        for i in range(b):
            samples.append(
                {
                    "points": pcs[i],
                    "cond": conds[i],
                    "hit_count": hit_counts[i],
                    "energy": flat["energy"][i:i + 1].clone(),
                    "theta": flat["theta"][i:i + 1].clone(),
                    "phi": flat["phi"][i:i + 1].clone(),
                }
            )
        return samples


def mdma_collate(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if len(samples) == 0:
        raise ValueError("mdma_collate: empty batch")
    lengths = torch.tensor(
        [int(s["points"].shape[0]) for s in samples], dtype=torch.long
    )
    n_max = max(1, int(lengths.max()))
    device = samples[0]["points"].device
    dtype = samples[0]["points"].dtype if samples[0]["points"].is_floating_point() else torch.float32
    points = torch.zeros((len(samples), n_max, 4), dtype=dtype, device=device)
    for i, sample in enumerate(samples):
        n = int(sample["points"].shape[0])
        if n:
            points[i, :n] = sample["points"]
    mask = torch.arange(n_max, device=device).unsqueeze(0) >= lengths.to(device).unsqueeze(1)
    out: dict[str, torch.Tensor] = {
        "points": points,
        "mask": mask.to(torch.bool),
        "cond": torch.stack([s["cond"] for s in samples]),
        "hit_count": torch.stack([s["hit_count"] for s in samples]),
    }
    for key in samples[0]:
        if key in ("points", "mask", "cond", "hit_count"):
            continue
        out[key] = torch.stack([s[key] for s in samples])
    return out


# ── dataset ─────────────────────────────────────────────────────────────


class CaloMDMADataset(Dataset):
    """LEMURS source + fitted stats -> MDMA point-cloud samples."""

    def __init__(
        self,
        source,
        indices,
        preprocess: MDMAPreprocess,
        condition_keys=CONDITION_KEYS,
    ) -> None:
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.preprocess = preprocess
        self.condition_keys = list(condition_keys)
        if self.condition_keys != list(CONDITION_KEYS):
            raise ValueError(
                f"CaloMDMADataset requires condition_keys {list(CONDITION_KEYS)}, "
                f"got {self.condition_keys}"
            )

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        local = np.asarray(indices, dtype=np.int64)
        return self._get_batch(local)

    def _get_batch(self, local: np.ndarray) -> list[dict[str, torch.Tensor]]:
        rows = self.source.read_rows(
            source_indices(self.source, self.indices, local),
            condition_keys=self.condition_keys,
        )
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
        theta = torch.from_numpy(np.ascontiguousarray(conditions[:, 0:1])).clone()
        phi = torch.from_numpy(np.ascontiguousarray(conditions[:, 1:2])).clone()

        samples = self.preprocess(
            {"showers": showers, "energy": energy, "theta": theta, "phi": phi}
        )
        truth_format = self.source.truth_format
        for sample in samples:
            sample[truth_format.energy_key] = sample.pop("energy")
            sample[self.condition_keys[0]] = sample.pop("theta")
            sample[self.condition_keys[1]] = sample.pop("phi")
        return samples
