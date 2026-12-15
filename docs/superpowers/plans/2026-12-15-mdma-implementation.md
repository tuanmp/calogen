# MDMA (Point-Cloud WGAN-GP) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the MDMA pure point-cloud WGAN-GP model to `calogen` for LEMURS FCCeeALLEGRO, with an empirical `n | log E` hit-count table for honest sampling, a Lightning datamodule/model, a sampler, and a CLI.

**Architecture:** Hits above a threshold become a variable-length point cloud `[E_enc, z, alpha, R]`; a cross-attention "mean-field" generator/critic WGAN-GP trains on padded, masked batches; sampling draws each event's hit count from a fitted `n | log E` table and decodes points back into the `(9,16,45)` truth grid by scatter-add.

**Tech Stack:** PyTorch, Lightning, numpy, h5py, scikit-learn (`PowerTransformer`), existing `calogen` data/sampler utilities.

**Spec:** `docs/superpowers/specs/2026-12-15-mdma-design.md`

## Global Constraints

- Run tests with `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/<file>.py -v` from the repo root; always set `HDF5_USE_FILE_LOCKING=FALSE` for HDF5.
- Do not modify existing CaloDREAM files; the only existing file changed is `calogen/sampler/__init__.py` (add export).
- Grid is `(R, Phi, Z) = (9, 16, 45)`; point feature order is `[E_enc, z_norm, alpha_norm, r_norm]`.
- Mask convention: boolean, `True` = **padded**. Padded positions are zero and must never influence a network output or loss.
- Condition vector (shape `(4,)` per event): `[log(E_MeV) - 10.0, (theta - pi/2)/0.5, phi/pi, n / avg_hit_count]`. Channel `-1` is the hit-count scalar; channels `:-1` feed the GLU gate.
- Default hit threshold `0.015` MeV; `hit_count_bins = 40`; `fit_n = 100_000`; stats cache files named `mdma_stats_<key>.npz`, corrupt/version-mismatched caches raise `ValueError`.
- No new dependencies; no `vit4hep` import in MDMA code.

## Review Focus

- **All-padding / single-hit events**: an event with `n = 1` must train/sample without NaNs; `HitCountTable.fit`/`sample` must reject `n < 1`; attention with one valid key must be finite.
- **Box-Cox domain**: `decode_energy` of large/small model outputs must clamp to a finite non-negative energy (never NaN from a negative base under a fractional power).
- **Mask leakage**: changing values at padded positions or padding to a longer length must not change `Gen` valid outputs, `Disc` scores, or the gradient-penalty value.
- **Hit-count table edges**: energies below/above the fitted range clamp to the first/last bin; sampling is reproducible for a fixed `np.random.Generator`.
- **Axis order**: building then decoding a truth point cloud must put energy back in the same `(R, Phi, Z)` cell, including asymmetric corner cells.

---

### Task 1: Stats, Box-Cox constants, and the empirical hit-count table

**Files:**
- Create: `calogen/data/datasets/mdma.py`
- Create: `tests/test_mdma_data.py`

**Interfaces:**
- Consumes: `calogen.data.sources.HDF5Source`, `calogen.data.data_util.truth_formats`.
- Produces:
  - `GRID=(9,16,45)`, `CONDITION_KEYS=("incident_theta","incident_phi")`, `THRESHOLD_MEV=0.015`, `HIT_COUNT_BINS=40`, `FIT_VERSION=1`
  - `HitCountTable` — fields `edges (K+1,) float64`, `starts (K+1,) int64`, `values (N,) int64`; `@classmethod fit(energy, hit_counts, n_bins=HIT_COUNT_BINS)`; `sample(energy, rng=None) -> np.ndarray (B,) int64`; `n_bins` property.
  - `MDMAStats` frozen dataclass — `boxcox_lambda`, `energy_mean`, `energy_scale`, `avg_hit_count`, `n_fit`, `hit_counts: HitCountTable`, `z_counts (45,) int64`, `alpha_counts (16,) int64`, `r_counts (9,) int64`; `.save(path)`, `.load(path) -> MDMAStats`, `.sample_hit_count(energy, rng=None)` (accepts numpy or torch `energy`).
  - `stats_cache_key(source, n_fit, threshold_mev, n_bins) -> str`
  - `fit_stats(source, source_indices, chunk=4096, threshold_mev=THRESHOLD_MEV, n_bins=HIT_COUNT_BINS, energy_hit_cap=2_000_000) -> MDMAStats`
  - `load_or_fit_stats(source, source_indices, cache_dir=None, chunk=4096, threshold_mev=THRESHOLD_MEV, n_bins=HIT_COUNT_BINS) -> MDMAStats`

- [ ] **Step 1: Write the failing tests** in `tests/test_mdma_data.py`:

```python
"""Tests for the MDMA point-cloud data path."""

import numpy as np
import pytest
import h5py

from calogen.data.data_util import truth_formats
from calogen.data.datasets import mdma as md
from calogen.data.sources import HDF5Source

R, PHI, Z = 9, 16, 45


def _make_h5(path, n=16, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.random((n, R, PHI, Z)).astype(np.float32) * 50.0
    s[rng.random(s.shape) < 0.99] = 0.0  # sparse: ~65 hits/event, varying counts
    e = (1e3 + rng.random(n).astype(np.float32) * 1e5)
    th = (0.9 + rng.random(n).astype(np.float32) * 1.3)
    ph = (-3.0 + rng.random(n).astype(np.float32) * 6.0)
    with h5py.File(path, "w") as f:
        f["showers"] = s
        f["incident_energy"] = e
        f["incident_theta"] = th
        f["incident_phi"] = ph
    return s, e, th, ph


@pytest.fixture
def h5_source(tmp_path):
    p = tmp_path / "d.h5"
    s, e, th, ph = _make_h5(p, n=16, seed=0)
    return HDF5Source(str(p), truth_formats["lemurs"]), s, e, th, ph


def _stats():
    rng = np.random.default_rng(3)
    e = np.linspace(1e3, 1e5, 200)
    n = (10 + rng.integers(0, 20, size=200)).astype(np.int64)
    return md.MDMAStats(
        boxcox_lambda=0.3, energy_mean=5.0, energy_scale=1.0,
        avg_hit_count=50.0, n_fit=100,
        hit_counts=md.HitCountTable.fit(e, n, n_bins=8),
        z_counts=np.full(Z, 10, dtype=np.int64),
        alpha_counts=np.full(PHI, 20, dtype=np.int64),
        r_counts=np.full(R, 30, dtype=np.int64),
    )


def test_hit_count_table_fit_sample_reproducible_and_rejects_zero():
    rng = np.random.default_rng(1)
    e = np.exp(rng.uniform(np.log(1e3), np.log(1e5), 4000))
    n = np.maximum(1, np.rint(900 * (e / 1e3) ** 0.5 + rng.normal(0, 20, 4000))).astype(np.int64)
    table = md.HitCountTable.fit(e, n, n_bins=8)
    assert table.n_bins == 8
    e_test = np.array([10.0, 1e3, 1e4, 1e5, 1e7])  # includes below/above range
    r1 = table.sample(e_test, rng=np.random.default_rng(7))
    r2 = table.sample(e_test, rng=np.random.default_rng(7))
    assert r1.shape == (5,) and r1.dtype == np.int64
    np.testing.assert_array_equal(r1, r2)
    assert r1.min() >= 1
    with pytest.raises(ValueError, match=">= 1"):
        md.HitCountTable.fit(e, np.zeros_like(n), n_bins=8)


def test_stats_save_load_and_corrupt_guard(tmp_path):
    stats = _stats()
    p = tmp_path / "mdma_stats_test.npz"
    stats.save(str(p))
    loaded = md.MDMAStats.load(str(p))
    assert loaded.n_fit == stats.n_fit
    assert loaded.avg_hit_count == pytest.approx(stats.avg_hit_count)
    assert loaded.boxcox_lambda == pytest.approx(stats.boxcox_lambda)
    np.testing.assert_array_equal(loaded.hit_counts.values, stats.hit_counts.values)
    np.testing.assert_array_equal(loaded.hit_counts.starts, stats.hit_counts.starts)
    np.testing.assert_array_equal(loaded.z_counts, stats.z_counts)
    np.testing.assert_array_equal(loaded.alpha_counts, stats.alpha_counts)
    np.testing.assert_array_equal(loaded.r_counts, stats.r_counts)
    sampled = stats.sample_hit_count(np.array([1e3, 1e5]), rng=np.random.default_rng(0))
    np.testing.assert_array_equal(
        sampled, stats.hit_counts.sample(np.array([1e3, 1e5]), rng=np.random.default_rng(0))
    )
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz")
    with pytest.raises(ValueError, match="corrupt"):
        md.MDMAStats.load(str(bad))
    np.savez(bad, boxcox_lambda=0.3, energy_mean=5.0, energy_scale=1.0,
             avg_hit_count=50.0, n_fit=1, fit_version=999, hc_edges=np.arange(3.0),
             hc_starts=np.arange(3), hc_values=np.arange(2))
    with pytest.raises(ValueError, match="fit_version"):
        md.MDMAStats.load(str(bad))


def test_fit_stats_and_cached_load(h5_source, tmp_path):
    source, showers, energy, _th, _ph = h5_source
    idx = np.arange(len(showers))
    stats = md.fit_stats(source, idx, threshold_mev=0.015, n_bins=4)
    hits = showers > 0.015
    expected_n = hits.sum(axis=(1, 2, 3))
    assert stats.n_fit == len(showers)
    assert stats.avg_hit_count == pytest.approx(expected_n.mean(), rel=1e-5)
    assert stats.energy_scale > 0 and stats.boxcox_lambda > 0
    assert stats.hit_counts.values.min() >= expected_n.min()
    np.testing.assert_array_equal(stats.z_counts, hits.sum(axis=(0, 1, 2)))
    np.testing.assert_array_equal(stats.alpha_counts, hits.sum(axis=(0, 1, 3)))
    np.testing.assert_array_equal(stats.r_counts, hits.sum(axis=(0, 2, 3)))
    cache = tmp_path / "cache"
    again = md.load_or_fit_stats(source, idx, cache_dir=str(cache), n_bins=4)
    assert again.avg_hit_count == pytest.approx(stats.avg_hit_count)
    key = md.stats_cache_key(source, len(showers), 0.015, 4)
    (cache / f"mdma_stats_{key}.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        md.load_or_fit_stats(source, idx, cache_dir=str(cache), n_bins=4)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py -v`
Expected: FAIL/collection error (`ImportError` / missing `mdma` module).

- [ ] **Step 3: Implement stats + table in `calogen/data/datasets/mdma.py`**

Implement the constants and classes above. Key algorithms:
- `HitCountTable.fit`: log-E quantile edges `np.quantile(np.log(E), np.linspace(0, 1, n_bins+1))`; nudge `edges[0] -= 1e-9`, `edges[-1] += 1e-9`; assign `idx = clip(searchsorted(edges, logE, "right") - 1, 0, n_bins - 1)`; raise `ValueError("need at least n_bins distinct energies")` if any bin is empty; raise `ValueError("hit_counts must be >= 1")` if `hit_counts.min() < 1`; store sorted `values` per bin contiguously with `starts`.
- `sample`: bin by the same searchsorted rule (clamped at edges); `rng = np.random.default_rng() if rng is None else rng`; per bin draw `u = rng.random(k)`, pick `values[start + minimum((u * count).astype(int), count - 1)]`; return `int64`.
- `fit_stats`: iterate `source.read_rows(indices[s:s+chunk], condition_keys=[])`; `hits = showers > threshold_mev`; `n = hits.sum(axis=(1, 2, 3))`; accumulate coordinate occupancy histograms over the fit window: `z_counts += hits.sum(axis=(0, 1, 2))` (45,), `alpha_counts += hits.sum(axis=(0, 1, 3))` (16,), `r_counts += hits.sum(axis=(0, 2, 3))` (9,) — used by the publication's DQ density; collect hit energy values `showers[hits]` until `energy_hit_cap` total (deterministic, file order); fit `sklearn.preprocessing.PowerTransformer(method="box-cox", standardize=True)` on those energies and read `lambdas_[0]`, `_scaler.mean_[0]`, `_scaler.scale_[0]`; `avg_hit_count = n.mean()`; fit `HitCountTable(E, n, n_bins)`. Empty fit set / no hits raises `ValueError`.
- `MDMAStats.save`: atomic `np.savez` to `path + ".tmp"` then `os.replace`, with keys `boxcox_lambda, energy_mean, energy_scale, avg_hit_count, n_fit, fit_version, hc_edges, hc_starts, hc_values, z_counts, alpha_counts, r_counts`. `load` wraps parse errors as `ValueError("corrupt MDMA stats cache at ...")`, checks exact keys, `fit_version == FIT_VERSION` (message contains `fit_version`), finite scalars, `energy_scale > 0`, `avg_hit_count >= 1`, coordinate counts shapes `(45,), (16,), (9,)` non-negative with positive totals, monotonically increasing edges, `starts` monotonic with `starts[-1] == len(values)`, `values.min() >= 1`.
- `stats_cache_key`: hash JSON `{v, path, size, mtime_ns, n_fit, threshold_mev, n_bins}` (`source.file_path` or `source.meta_path`, `os.stat`) with sha1[:12]. `load_or_fit_stats` caches under `<cache_dir>/mdma_stats_<key>.npz`, returns cached without refitting, raises on corrupt cache.

- [ ] **Step 4: Run tests to verify they pass**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add calogen/data/datasets/mdma.py tests/test_mdma_data.py
git commit -m "feat(mdma): add stats, box-cox constants, and empirical hit-count table"
```

---

### Task 2: Preprocess, point-cloud decode, collate, and dataset

**Files:**
- Modify: `calogen/data/datasets/mdma.py`
- Modify: `tests/test_mdma_data.py`

**Interfaces:**
- Consumes: Task 1 constants/classes (including coordinate occupancy histograms for the publication's DQ density); `from calogen.data.datasets.calodream import source_indices`.
- Produces:
  - `MDMAPreprocess(stats, threshold_mev=THRESHOLD_MEV, jitter=True)` with
    `encode_energy(e) -> Tensor`, `decode_energy(z) -> Tensor`,
    `encode_conditions(energy, theta, phi) -> (B,3) Tensor`,
    `cond_vector(energy, theta, phi, hit_count) -> (B,4) Tensor`,
    `to_point_cloud(showers) -> list[Tensor (N_i,4)]`,
    `points_to_showers(points, mask=None) -> (B,9,16,45) float32`,
    `__call__(batch) -> list[dict]` keys `points, cond, hit_count, energy, theta, phi`.
  - `mdma_collate(samples) -> dict` with `points (B,Nmax,4)`, `mask (B,Nmax) bool True=pad`, `cond (B,4)`, `hit_count (B,)`, plus stacked extra keys.
  - `CaloMDMADataset(source, indices, preprocess, condition_keys=CONDITION_KEYS)`.

- [ ] **Step 1: Append failing tests** to `tests/test_mdma_data.py`:

```python
import torch


def test_boxcox_and_conditions_roundtrip():
    stats = _stats()
    pre = md.MDMAPreprocess(stats)
    x = torch.tensor([100.0, 1000.0, 1e4], dtype=torch.float32)
    torch.testing.assert_close(pre.decode_energy(pre.encode_energy(x)), x, rtol=1e-4, atol=1e-3)
    e = torch.tensor([[1000.0], [1e5]])
    th = torch.tensor([[1.5707964], [1.5707964]])
    ph = torch.tensor([[0.0], [3.1415927]])
    base = pre.encode_conditions(e, th, ph)
    assert base.shape == (2, 3)
    torch.testing.assert_close(base[:, 0], torch.log(e.reshape(-1)) - 10.0)
    torch.testing.assert_close(base[:, 1], torch.zeros(2), atol=1e-5)
    torch.testing.assert_close(base[:, 2], torch.tensor([0.0, 1.0]), atol=1e-5)
    cond = pre.cond_vector(e, th, ph, torch.tensor([100, 25]))
    torch.testing.assert_close(cond[:, 3], torch.tensor([2.0, 0.5]))
    torch.testing.assert_close(cond[:, :3], base)


def test_point_cloud_coordinates_and_roundtrip():
    showers = torch.zeros(1, R, PHI, Z)
    showers[0, 2, 5, 7] = 123.0
    showers[0, 8, 15, 44] = 456.0
    pre = md.MDMAPreprocess(_stats(), jitter=False)
    pcs = pre.to_point_cloud(showers)
    assert len(pcs) == 1 and pcs[0].shape == (2, 4)
    z_bin = torch.floor(pcs[0][:, 1] * Z).long()
    a_bin = torch.floor(pcs[0][:, 2] * PHI).long()
    r_bin = torch.floor(pcs[0][:, 3] * R).long()
    assert sorted(zip(r_bin.tolist(), a_bin.tolist(), z_bin.tolist())) == [(2, 5, 7), (8, 15, 44)]
    rec = pre.points_to_showers(pcs[0].unsqueeze(0))
    torch.testing.assert_close(rec[0, 2, 5, 7], showers[0, 2, 5, 7], rtol=1e-4, atol=1e-2)
    torch.testing.assert_close(rec[0, 8, 15, 44], showers[0, 8, 15, 44], rtol=1e-4, atol=1e-2)
    assert int((rec > 0).sum()) == 2
    # masked points are ignored and colliding cells sum
    pts = torch.zeros(1, 3, 4)
    pts[0, :2, 1:] = torch.tensor([7.5 / Z, 5.5 / PHI, 2.5 / R])
    pts[0, :2, 0] = pre.encode_energy(torch.tensor([100.0, 50.0]))
    pts[0, 2] = 1e6
    mask = torch.tensor([[False, False, True]])
    rec2 = pre.points_to_showers(pts, mask)
    torch.testing.assert_close(rec2[0, 2, 5, 7], torch.tensor(150.0), rtol=1e-4, atol=1e-2)
    # decoded energy never NaN on wild model outputs
    wild = torch.tensor([[[-1e4, -2.0, 3.0, 9.0], [1e4, 2.0, -3.0, -9.0]]])
    assert torch.isfinite(pre.points_to_showers(wild)).all()


def test_dequantization_uses_neighbour_count_linear_density():
    from dataclasses import replace

    counts = np.full(Z, 10, dtype=np.int64)
    counts[0], counts[1] = 1, 9  # pdf ∝ 1 + 8u -> analytic mean 19/30
    stats = replace(_stats(), z_counts=counts)
    torch.manual_seed(0)
    sh = torch.zeros(400, R, PHI, Z)
    sh[:, 0, 0, 0] = 5.0  # one hit per event in z bin 0, alpha bin 0, r bin 0
    pre = md.MDMAPreprocess(stats, jitter=True)
    pcs = pre.to_point_cloud(sh)
    z_off = torch.stack([p[0, 1] for p in pcs]) * Z
    a_off = torch.stack([p[0, 2] for p in pcs]) * PHI
    r_off = torch.stack([p[0, 3] for p in pcs]) * R
    assert (z_off >= 0).all() and (z_off < 1).all()
    assert float(z_off.mean()) == pytest.approx(19.0 / 30.0, abs=0.04)
    assert float(a_off.mean()) == pytest.approx(0.5, abs=0.04)  # alpha uniform
    assert float(r_off.mean()) == pytest.approx(0.5, abs=0.04)  # flat counts


def test_preprocess_batch_collate_and_dataset_keys(h5_source):
    source, showers, energy, theta, phi = h5_source
    stats = md.fit_stats(source, np.arange(len(showers)), n_bins=4)
    pre = md.MDMAPreprocess(stats, jitter=False)
    batch = {
        "showers": torch.from_numpy(showers).clone(),
        "energy": torch.from_numpy(energy).reshape(-1, 1).clone(),
        "theta": torch.from_numpy(theta).reshape(-1, 1).clone(),
        "phi": torch.from_numpy(phi).reshape(-1, 1).clone(),
    }
    samples = pre(batch)
    assert len(samples) == len(showers)
    for s in samples:
        assert set(s) == {"points", "cond", "hit_count", "energy", "theta", "phi"}
        assert s["points"].shape == (int(s["hit_count"]), 4)
        assert s["cond"].shape == (4,)
        assert float(s["cond"][3]) == pytest.approx(int(s["hit_count"]) / stats.avg_hit_count)
    collated = md.mdma_collate(samples)
    max_n = int(max(int(s["hit_count"]) for s in samples))
    assert collated["points"].shape == (len(samples), max_n, 4)
    assert collated["mask"].shape == (len(samples), max_n) and collated["mask"].dtype == torch.bool
    assert (~collated["mask"]).sum(1).tolist() == [int(s["hit_count"]) for s in samples]
    assert (collated["points"][collated["mask"]] == 0).all()
    ds = md.CaloMDMADataset(source, np.arange(len(showers)), pre)
    items = ds.__getitems__([0, 1])
    for key in ("points", "cond", "hit_count", "incident_energy", "incident_theta", "incident_phi"):
        assert key in items[0]
    assert float(items[0]["incident_energy"]) == pytest.approx(float(energy[0]), rel=1e-6)
    assert float(items[0]["incident_theta"]) == pytest.approx(float(theta[0]), rel=1e-6)
    out = md.mdma_collate(items)
    assert out["incident_energy"].shape == (2, 1)
    with pytest.raises(ValueError, match="condition_keys"):
        md.CaloMDMADataset(source, np.arange(len(showers)), pre, condition_keys=("incident_phi", "incident_theta"))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py -v`
Expected: FAIL (`MDMAPreprocess` / `mdma_collate` not defined).

- [ ] **Step 3: Implement in `calogen/data/datasets/mdma.py`**

- Box-Cox encode/decode (torch, float64 math returning input dtype): `bc = log(e)` if `abs(lam) < 1e-8` else `(e**lam - 1)/lam`; `z = (bc - mean)/scale`; inverse `bc = z*scale + mean`; `e = exp(bc)` if `abs(lam)<1e-8` else `(bc*lam + 1).clamp_min(1e-12)**(1/lam)`; `decode_energy` returns `.clamp_min(0)`.
- `encode_conditions`: reshape inputs `(B,)`; return `torch.stack([log(E)-10, (theta - pi/2)/0.5, phi/pi], dim=1).float()`. `cond_vector`: cat `[encode_conditions, hit_count.float().reshape(-1,1) / avg_hit_count]`.
- `to_point_cloud`: for each event, `idx = torch.nonzero(sh > threshold, as_tuple=False)` giving `(r, phi_bin, z)`; de-quantization offsets `(u_z, u_a, u_r) ∈ [0,1)^3` are the publication's DQLinear density (`arXiv:2408.04997` §2.2, `LinearInterpolatedDistribution`): for a cell coordinate bin `k` with training occupancy counts `n_k` and neighbour `n_{k+1}` (last bin uses `n_{k+1}=n_k`), draw `q ~ U(0,1)` and invert the linear-density CDF of `p(u) ∝ n_k + (n_{k+1} - n_k) u`: `u = q` if `|n_{k+1}-n_k| < 1e-12`, else `u = (-n_k + sqrt(n_k^2 + 2*(n_{k+1}-n_k)*q*K)) / (n_{k+1}-n_k)` with `K = (n_k + n_{k+1}) / 2`, clamped to `[0,1]`; use `stats.z_counts` for `z`, `stats.r_counts` for `R`, and uniform `u_a ~ U(0,1)` for `alpha` (matching upstream `DQLinear.transform`, `if i != 1`). With `jitter=False` use deterministic `u = 0.5` for all three. Then `z_norm=(idx[:,2]+u_z)/Z`, `alpha_norm=(idx[:,1]+u_a)/PHI`, `r_norm=(idx[:,0]+u_r)/R`; features `[encode_energy(e), z_norm, alpha_norm, r_norm]`; never mutate input.
- `points_to_showers`: valid = `~mask` (or all True); energy `decode_energy(points[...,0]).clamp_min(0)` zeroed at invalid; coords clamped to `[0,1]`, bins `floor(coord*K).long().clamp(0,K-1)`; flat index `r*(PHI*Z) + alpha*Z + z`; `scatter_add_` into `(B, R*PHI*Z)`; return `(B,R,PHI,Z)` float32.
- `__call__`: input batch validation (4-D showers, shapes); list of per-event dicts; `hit_count = torch.tensor(N_i, dtype=torch.long)`; `energy/theta/phi` keep `(1,)` slices.
- `mdma_collate`: `Nmax = max(len(s["points"]))`; fill `points`, `mask = arange(Nmax)[None,:] >= lengths[:,None]`; stack `cond`, `hit_count`, and every other key with `torch.stack`.
- `CaloMDMADataset`: enforce `list(condition_keys) == list(CONDITION_KEYS)` else `ValueError` with `condition_keys` in message; `_get_batch` reads rows, passes `showers/energy/theta/phi`, renames each sample's `energy` → `truth_format.energy_key`, `theta` → `condition_keys[0]`, `phi` → `condition_keys[1]`; `__getitems__` returns list of dicts, `__getitem__` returns `[0]` of singleton.

- [ ] **Step 4: Run tests to verify they pass**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add calogen/data/datasets/mdma.py tests/test_mdma_data.py
git commit -m "feat(mdma): point-cloud preprocess, decode, collate, dataset"
```

---

### Task 3: DataModule

**Files:**
- Create: `calogen/data/datamodules/mdma.py`
- Modify: `tests/test_mdma_data.py`

**Interfaces:**
- Consumes: Task 1/2 (`load_or_fit_stats`, `MDMAPreprocess`, `CaloMDMADataset`, `mdma_collate`, `CONDITION_KEYS`); `BaseDataModule`, `MemmapMixin`, `truth_formats`, `HDF5Source`, `MemmapSource`.
- Produces: `CaloMDMADataModule(BaseDataModule, MemmapMixin)` with `setup()`, `stats: MDMAStats`, `threshold_mev`, `hit_count_bins`, `num_train_samples`, `train_dataloader`/`val_dataloader`/`test_dataloader` using `collate_fn=mdma_collate`.

- [ ] **Step 1: Append failing tests** to `tests/test_mdma_data.py`:

```python
def test_datamodule_split_batches_and_truth_names(tmp_path):
    from calogen.data.datamodules.mdma import CaloMDMADataModule

    tr = tmp_path / "train.h5"; va = tmp_path / "val.h5"
    _make_h5(tr, n=16, seed=0)
    _s_val, e_val, _th, _ph = _make_h5(va, n=8, seed=5)
    dm = CaloMDMADataModule(
        str(tr), str(va), batch_size=4, val_frac=0.25, shuffle=False,
        cache_mode="none", fit_n=8, fit_chunk=8, hit_count_bins=4, num_workers=0,
        predict_batch_size=4,
    )
    dm.setup()
    assert dm.num_train_samples == 12
    assert isinstance(dm.stats, md.MDMAStats)
    batch = next(iter(dm.train_dataloader()))
    for key in ("points", "mask", "cond", "hit_count", "incident_energy", "incident_theta", "incident_phi"):
        assert key in batch
    assert batch["points"].shape[0] == 4 and batch["mask"].dtype == torch.bool
    assert (~batch["mask"]).sum(1).tolist() == batch["hit_count"].tolist()
    test_batch = next(iter(dm.test_dataloader()))
    np.testing.assert_allclose(
        test_batch["incident_energy"].numpy().reshape(-1), e_val[:4], rtol=1e-6
    )


def test_datamodule_memmap_and_bad_cache_mode(tmp_path):
    from calogen.data.datamodules.mdma import CaloMDMADataModule

    tr = tmp_path / "train.h5"; va = tmp_path / "val.h5"
    _make_h5(tr, n=16, seed=0); _make_h5(va, n=8, seed=5)
    cache = tmp_path / "cache"
    kw = dict(data_path=str(tr), val_data_path=str(va), batch_size=4, val_frac=0.25,
              shuffle=False, fit_n=8, fit_chunk=8, hit_count_bins=4, num_workers=0,
              cache_dir=str(cache))
    dm = CaloMDMADataModule(cache_mode="memmap", **kw)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["points"].ndim == 3
    assert any(cache.glob("train_*.json")) and any(cache.glob("val_*.json"))
    dm_again = CaloMDMADataModule(cache_mode="memmap", **kw)
    dm_again.setup()
    assert next(iter(dm_again.val_dataloader()))["points"].shape[0] == 4
    bad = CaloMDMADataModule(cache_mode="bogus", **{**kw, "cache_dir": ""})
    with pytest.raises(ValueError, match="cache_mode"):
        bad.setup()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py -v`
Expected: FAIL (`ModuleNotFoundError: calogen.data.datamodules.mdma`).

- [ ] **Step 3: Implement `calogen/data/datamodules/mdma.py`**

Mirror `CaloDREAMDataModule`:
- `__init__(data_path, val_data_path, batch_size, dataset="lemurs", condition_keys=CONDITION_KEYS, val_frac=0.01, shuffle=True, num_workers=0, predict_batch_size=1000, predict_multiplier=1, cache_mode="none", cache_dir="", cache_chunk=1024, stats_cache_dir="", fit_n=100_000, fit_chunk=4096, threshold_mev=THRESHOLD_MEV, hit_count_bins=HIT_COUNT_BINS, **kwargs)`; call `super().__init__(batch_size=..., predict_batch_size=..., num_workers=..., shuffle=..., predict_multiplier=...)`; `save_hyperparameters(ignore=["kwargs"])`; store attrs.
- `setup`: `source = HDF5Source(self.data_path, truth_format)`; `n_fit = min(self.fit_n, len(source))`; `self.stats = load_or_fit_stats(source, np.arange(n_fit), cache_dir=self.stats_cache_dir or self.cache_dir or None, chunk=self.fit_chunk, threshold_mev=self.threshold_mev, n_bins=self.hit_count_bins)`; log `rank_zero_info("[MDMA] stats ...")`; `preprocess = MDMAPreprocess(self.stats, threshold_mev=self.threshold_mev)`; split with `RandomState(42)` permutation, `n_val = int(size * val_frac)`, sorted indices; cache handling identical (`cache_mode == "memmap"` using `MemmapMixin` methods, `"none"` else raise `ValueError` containing `cache_mode`); build train/val datasets and test dataset over `HDF5Source(self.val_data_path, truth_format)` and `np.arange(len(test_source))`.
- Override `train_dataloader`, `val_dataloader`, `test_dataloader` passing `collate_fn=mdma_collate` into `self._dl_kwargs(...)` (`shuffle=self.shuffle` for train, `False` for val; test uses `batch_size=self.predict_batch_size`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add calogen/data/datamodules/mdma.py tests/test_mdma_data.py
git commit -m "feat(mdma): datamodule with point-cloud collate and memmap cache"
```

---

### Task 4: Generator/critic networks

**Files:**
- Create: `calogen/models/mdma/model.py`
- Create: `calogen/models/mdma/__init__.py`
- Create: `tests/test_mdma_model.py`

**Interfaces:**
- Produces (exported from `calogen.models.mdma`):
  - `CosineWarmupScheduler(optimizer, warmup: int, max_iters: int)`
  - `MultiheadL2Attention(embed_size, num_heads)`; `forward(Q, K, V, key_padding_mask=None, need_weights=False)` returns `(out, None)`.
  - `CloudNorm(eps=1e-5)`; `forward(point_cloud, mask=None)`.
  - `Block(embed_dim, num_heads, hidden, dropout, cond_dim, glu, cloudnorm, critic, L2=False)`; `forward(x, x_cls, cond, mask) -> (x, x_cls, None)`.
  - `Gen(n_dim=4, l_dim_gen=16, hidden_gen=128, num_layers_gen=4, heads_gen=16, cond_dim=4, cloudnormgen=False, glu=True, L2=True)`; attribute `avg_n: float = 1.0`; `forward(x, mask, cond) -> (B, N, n_dim)` with padded rows zero. `cond` shape `(B, 1, cond_dim)`.
  - `Disc(n_dim=4, l_dim=16, hidden=128, num_layers=3, heads=8, dropout=0.0, cond_dim=4, cloudnorm=False, glu=True, L2=True)`; attribute `avg_n: float = 1.0`; `forward(x, mask, cond) -> (score (B,1,1), mean_field (B,1,l_dim))` (mean field = last Block's `x_cls`, matching upstream `mean_field = x_cls.clone()`).

- [ ] **Step 1: Write failing tests** in `tests/test_mdma_model.py`:

```python
"""Tests for the MDMA generator/critic networks."""

import torch

from calogen.models.mdma import Disc, Gen, MultiheadL2Attention

GEN = dict(n_dim=4, l_dim_gen=16, hidden_gen=32, num_layers_gen=2, heads_gen=2,
           cond_dim=4, cloudnormgen=False, glu=True, L2=True)
DISC = dict(n_dim=4, l_dim=16, hidden=32, num_layers=2, heads=4, dropout=0.0,
            cond_dim=4, cloudnorm=False, glu=True, L2=True)


def _models():
    gen = Gen(**GEN); gen.avg_n = 100.0
    disc = Disc(**DISC); disc.avg_n = 100.0
    gen.eval(); disc.eval()  # freeze spectral-norm power-iteration buffers
    return gen, disc


def test_gen_disc_shapes():
    gen, disc = _models()
    x = torch.randn(2, 7, 4)
    mask = torch.tensor([[False] * 5 + [True] * 2, [False] * 3 + [True] * 4])
    cond = torch.randn(2, 1, 4)
    out = gen(x, mask, cond)
    assert out.shape == (2, 7, 4) and torch.isfinite(out).all()
    assert (out[mask] == 0).all()
    score, mf = disc(out, mask, cond)
    assert score.shape == (2, 1, 1) and mf.shape == (2, 1, 16)
    assert torch.isfinite(score).all() and torch.isfinite(mf).all()


def test_padding_does_not_leak_gen_or_disc():
    gen, disc = _models()
    valid = torch.randn(1, 5, 4)
    cond = torch.randn(1, 1, 4)
    x_a = torch.zeros(1, 9, 4); x_a[0, :5] = valid
    mask_a = torch.tensor([[False] * 5 + [True] * 4])
    x_b = x_a.clone()
    x_b[0, 5:] = 999.0 * torch.randn(4, 4)
    out_a = gen(x_a, mask_a, cond); out_b = gen(x_b, mask_a, cond)
    torch.testing.assert_close(out_a[0, :5], out_b[0, :5], atol=1e-5, rtol=1e-5)
    assert (out_a[mask_a] == 0).all()
    sa, ma = disc(x_a, mask_a, cond); sb, mb = disc(x_b, mask_a, cond)
    torch.testing.assert_close(sa, sb, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ma, mb, atol=1e-5, rtol=1e-5)
    # single valid hit is finite for both networks
    mask1 = torch.ones(1, 4, dtype=torch.bool); mask1[0, 0] = False
    x1 = torch.randn(1, 4, 4)
    o1 = gen(x1, mask1, cond)
    assert torch.isfinite(o1).all()
    s1, m1 = disc(o1, mask1, cond)
    assert torch.isfinite(s1).all() and torch.isfinite(m1).all()


def test_multihead_l2_attention_shapes_and_mask():
    attn = MultiheadL2Attention(16, 4)
    q = torch.randn(2, 1, 16)  # mean-field query length 1
    k = torch.randn(2, 5, 16)
    mask = torch.tensor([[False] * 3 + [True] * 2, [False] * 5 + [True] * 0])
    out, _ = attn(q, k, k, key_padding_mask=mask)
    assert out.shape == (2, 1, 16) and torch.isfinite(out).all()
    k2 = k.clone(); k2[mask] = 1e3
    out2, _ = attn(q, k2, k2, key_padding_mask=mask)
    torch.testing.assert_close(out, out2, atol=1e-5, rtol=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_model.py -v`
Expected: collection error (`cannot import name 'Disc'`).

- [ ] **Step 3: Implement `calogen/models/mdma/model.py` and `__init__.py`**

Port the calibrated MDMA configuration cleanly:
- `CosineWarmupScheduler`: same factor as upstream (`0.5*(1+cos(pi*step/max_iters))`, linear warmup `step/warmup`, decay `max_iters/step` past `max_iters`).
- `MultiheadL2Attention`: spectral-norm `q/k/v/out` `nn.Linear(embed_size, embed_size, bias=False)`; reshape to heads; distances `-||Q_i - K_j||_2`; mask with `key_padding_mask[:, None, None, :]` → `masked_fill(..., -inf)` (mask shape `(B, Lk)`; broadcast over heads and queries); softmax last dim; `out = scores @ V`; reshape `(B, Lq, embed)`; return `(self.out(out), None)`. Guard all-masked keys: if a query has all keys masked, replace NaNs with 0 (only possible if an event has 0 valid hits, which callers reject). This is used only for critic blocks when `L2=True` (matching upstream `critic and L2`); generator blocks use standard `nn.MultiheadAttention(hidden, num_heads, batch_first=True, dropout=0.0)` (note both called with `need_weights=False`).
- `CloudNorm`: valid = `~mask` (or all True); per-feature mean/var over valid points, denominator clamped `>= 1`; normalize and zero invalid.
- `Block`: linears `nn.Linear` (wrapped in `torch.nn.utils.spectral_norm` when `critic=True`); `cond_cls = nn.Linear(cond_dim - 1, hidden)`; forward as spec: `res, res_cls`; `x = fc0(act(x))`; cloudnorm; `x_cls = ln(fc0(act(x_cls)))`; attention `self.attn(x_cls, x, x, key_padding_mask=mask, need_weights=False)`; `x_cls = fc1_cls(cat([x_cls, cond[..., -1:]]))`; `if glu: x_cls = act(F.glu(cat([x_cls, cond_cls(cond[..., :-1])])))`; `x = fc1(cat([x, x_cls.expand])) + res`; `x_cls = act(fc2_cls(x_cls))`; return `(x, x_cls, None)`. `fc0` maps `embed_dim -> hidden` for both `x` and `x_cls`; `fc1_cls` is `hidden+1 -> hidden`; `cond_cls` is `(cond_dim-1) -> hidden`; `fc1` is `2*hidden -> embed_dim`; `fc2_cls` is `hidden -> embed_dim`; the attention width is `hidden`. (`cond_cls` input `cond[..., :-1]` is the energy-only gate when `cond_dim=2`, matching upstream, and adds theta/phi for LEMURS.)
- `Gen`: requires `cond_dim >= 2`; embed `n_dim -> l_dim_gen`; `self.cond = nn.Linear(cond_dim - 1, l_dim_gen)`; forward: `x = act(embed(x))`; zero masked (`x = x * (~mask).unsqueeze(-1)`); `x = F.glu(cat([x, cond_proj(cond[..., :-1]).expand(-1, N, -1)], -1))`; zero masked; `x_cls = x.sum(1, keepdim=True) / self.avg_n`; loop blocks passing `cond` and zero `x` masked after each; `x = out(act(x)) * valid_mask`; return x. Blocks are `critic=False`, so every block's attention is standard dot-product `nn.MultiheadAttention(hidden, heads_gen, batch_first=True, dropout=0.0)`; `L2` does not switch generator attention (upstream condition is `critic and L2`). `x` and `x_cls` stay width `embed_dim = l_dim_gen` between blocks; inside a block `fc0` maps them to `hidden` for attention.
- `Disc`: use the legacy functional `torch.nn.utils.spectral_norm` wrapper (matching upstream imports; no `parametrizations.spectral_norm` private internals or extra power-iteration loops): `embbed = spectral_norm(nn.Linear(n_dim, l_dim))`; encoder blocks with `critic=True, L2=L2` (so `L2=True` uses `MultiheadL2Attention(hidden, heads)` and all Block linears are spectral-norm wrapped); `out = spectral_norm(nn.Linear(l_dim, 1))`; `embbed_cls = spectral_norm(nn.Linear(l_dim + cond_dim, l_dim))`; `fc1 = nn.Linear(l_dim + cond_dim, hidden)`; `fc2 = nn.Linear(hidden, l_dim)` (matching upstream: `fc1`/`fc2` are **not** spectral-norm wrapped — the upstream loop wraps only `self.encoder` blocks); forward: `x = act(embbed(x))`; zero masked; `x_cls = cat([(x.sum(1)/avg_n).unsqueeze(1), cond], -1)`; `x_cls = act(embbed_cls(x_cls))`; loop blocks; keep the last block's `x_cls` (width `l_dim`) as `mean_field` (`mean_field = x_cls.clone()` after each block, matching upstream); zero masked x after each block; final `x_cls = act(fc2(act(fc1(act(cat([x_cls, cond], -1))))))`; return `(out(x_cls), mean_field)`.
- `__init__.py` exports `CaloMDMAModule` (added in Task 5) lazily or after Task 5; for Task 4 export `Gen, Disc, MultiheadL2Attention, CloudNorm, Block, CosineWarmupScheduler`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_model.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add calogen/models/mdma/model.py calogen/models/mdma/__init__.py tests/test_mdma_model.py
git commit -m "feat(mdma): add mean-field WGAN generator and critic networks"
```

---

### Task 5: Lightning module (WGAN-GP training, validation, sampling)

**Files:**
- Create: `calogen/models/mdma/lightning.py`
- Modify: `calogen/models/mdma/__init__.py`
- Modify: `tests/test_mdma_model.py`

**Interfaces:**
- Consumes: Task 4 `Gen`, `Disc`, `CosineWarmupScheduler`; `BaseGenerativeModule`.
- Produces: `CaloMDMAModule(BaseGenerativeModule)` — `plugin_name = "mdma"`; init args `gen_params: dict, disc_params: dict, avg_hit_count: float = 2715.0, lr: float = 1e-4, betas=(0.0, 0.999), eps=1e-14, weight_decay: float = 0.0, gen_every: int = 3, lambda_gp: float = 100.0, mean_field_loss: bool = True, mean_field_steps: int = 50_000, warmup_steps: int = 2000, max_iters: int = 3_000_000`; methods `set_avg_hit_count(float)`, `_unpack(batch)`, `_gradient_penalty(real, fake, mask, cond)`, `training_step`, `validation_step`, `configure_optimizers`, `sample_points(mask, cond)`, `log_prob` (raises).

- [ ] **Step 1: Append failing tests** to `tests/test_mdma_model.py`:

```python
import lightning as L
from torch.utils.data import DataLoader, Dataset

from calogen.models.mdma import CaloMDMAModule


def _module():
    return CaloMDMAModule(
        gen_params=GEN, disc_params=DISC, avg_hit_count=50.0, lr=1e-3,
        gen_every=2, mean_field_steps=2, warmup_steps=1, max_iters=10,
        lambda_gp=10.0,
    )


class _BatchDS(Dataset):
    def __init__(self, n=8, len_pts=5):
        torch.manual_seed(0)
        self.points = torch.randn(n, len_pts, 4)
        self.mask = torch.zeros(n, len_pts, dtype=torch.bool)
        self.mask[:, -1] = True
        self.cond = torch.randn(n, 4)

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        return {"points": self.points[i], "mask": self.mask[i], "cond": self.cond[i]}


def test_module_unpack_optimizers_and_sync():
    module = _module()
    batch = {
        "points": torch.randn(2, 5, 4),
        "mask": torch.tensor([[False] * 4 + [True], [False] * 3 + [True] * 2]),
        "cond": torch.randn(2, 4),
    }
    batch["points"][batch["mask"]] = 7.0  # padded values must be zeroed on unpack
    points, mask, cond = module._unpack(batch)
    assert points.shape == (2, 5, 4) and mask.shape == (2, 5) and cond.shape == (2, 1, 4)
    assert (points[mask] == 0).all()
    opts, scheds = module.configure_optimizers()
    assert len(opts) == 2 and len(scheds) == 2
    assert isinstance(opts[0], torch.optim.AdamW)
    module.set_avg_hit_count(77.0)
    assert module.gen_net.avg_n == 77.0 and module.dis_net.avg_n == 77.0


def test_gradient_penalty_ignores_padding():
    module = _module()
    torch.manual_seed(1)
    batch = {
        "points": torch.randn(2, 5, 4),
        "mask": torch.tensor([[False] * 4 + [True], [False] * 5 + [True] * 0]),
        "cond": torch.randn(2, 4),
    }
    real, mask, cond = module._unpack(batch)
    fake = real + 0.1 * torch.randn_like(real)
    gp1 = module._gradient_penalty(real, fake, mask, cond)
    assert torch.isfinite(gp1)
    fake2 = fake.clone(); fake2[mask] = 1e3
    real2 = real.clone(); real2[mask] = -1e3
    gp2 = module._gradient_penalty(real2, fake2, mask, cond)
    torch.testing.assert_close(gp1, gp2, atol=1e-5, rtol=1e-5)


def test_sample_points_shape_masked_and_reproducible():
    module = _module()
    mask = torch.tensor([[False] * 3 + [True] * 2, [False] * 4 + [True]])
    cond = torch.randn(2, 4)
    torch.manual_seed(3); a = module.sample_points(mask, cond)
    torch.manual_seed(3); b = module.sample_points(mask, cond)
    assert a.shape == (2, 5, 4) and torch.isfinite(a).all()
    assert not a.requires_grad
    assert (a[mask] == 0).all()
    torch.testing.assert_close(a, b)


def test_trainer_two_steps_and_validation():
    module = _module()
    loader = DataLoader(_BatchDS(8, 5), batch_size=4)
    trainer = L.Trainer(
        max_steps=2, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
        limit_val_batches=0, accelerator="cpu",
    )
    trainer.fit(module, train_dataloaders=loader)
    d_loss = trainer.callback_metrics.get("train_d_loss")
    assert d_loss is not None and torch.isfinite(d_loss)
    assert trainer.global_step == 2 and module.step == 2
    metrics = trainer.validate(module, dataloaders=loader, verbose=False)
    assert "val_loss" in metrics[0] and torch.isfinite(torch.tensor(metrics[0]["val_loss"]))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_model.py -v`
Expected: FAIL (`cannot import name 'CaloMDMAModule'`).

- [ ] **Step 3: Implement `calogen/models/mdma/lightning.py` and export it**

- `__init__`: `super().__init__()`; `save_hyperparameters()`; `self.automatic_optimization = False`; build `self.gen_net = Gen(**gen_params)`, `self.dis_net = Disc(**disc_params)`; `self.n_dim = int(gen_params.get("n_dim", 4))`; `self.step = 0` (explicit outer-step counter mirroring upstream `MDMA.step`); `self.set_avg_hit_count(avg_hit_count)`.
- `set_avg_hit_count(value)`: set `self.avg_hit_count = float(value)`, `self.gen_net.avg_n`, `self.dis_net.avg_n`.
- `on_fit_start`: if `getattr(self.trainer, "datamodule", None)` has non-None `stats` with `avg_hit_count`, call `set_avg_hit_count(stats.avg_hit_count)` and set `self.hparams.avg_hit_count = self.avg_hit_count`.
- `_unpack(batch)`: `points = batch["points"].float()`; `mask = batch["mask"].bool()`; `points = points * (~mask).unsqueeze(-1)`; `cond = batch["cond"].float().unsqueeze(1)`; return `(points, mask, cond)`.
- `_generate(points, mask, cond)`: `z = torch.randn_like(points); z[mask] = 0`; return `self.gen_net(z, mask, cond)`.
- `_gradient_penalty(real, fake, mask, cond)`: valid=`~mask`; `alpha = torch.rand(B,1,1,...)`; `interp = (alpha*real + (1-alpha)*fake) * valid.unsqueeze(-1)`; `interp.requires_grad_(True)`; `score, _ = self.dis_net(interp, mask, cond)`; `grads = autograd.grad(score.sum(), interp, create_graph=True)[0]`; `gnorm = ((grads**2).sum(-1) * valid.float()).sum(1).sqrt().clamp_min(1e-12)`; return `((gnorm - 1) ** 2).mean()`.
- `training_step(batch, batch_idx)`: manual opt. `opt_d, opt_g = self.optimizers()`; `sched_d, sched_g = self.lr_schedulers()`; unpack; with `torch.no_grad()` generate `fake = self._generate(points, mask, cond)`; `pred_real, mean_field_real = self.dis_net(points, mask, cond)`; `pred_fake, _ = self.dis_net(fake, mask, cond)`; `d_loss = (-pred_real + pred_fake).mean() + lambda_gp * self._gradient_penalty(points, fake, mask, cond)`; `opt_d.zero_grad(); self.manual_backward(d_loss); opt_d.step()`; if `self.step % self.hparams.gen_every == 0`: `fake_g = self._generate(points, mask, cond)`; `pred_g, mf_g = self.dis_net(fake_g, mask, cond)`; `g_loss = (-pred_g).mean()`; if `self.hparams.mean_field_loss and self.step < self.hparams.mean_field_steps`: `g_loss = g_loss + F.mse_loss(mf_g, mean_field_real.detach())`; `opt_g.zero_grad(); self.manual_backward(g_loss); opt_g.step()`; log `train_g_loss`; always `sched_d.step(); sched_g.step()`; log `train_d_loss` detached with `batch_size=points.shape[0]`, `on_step=True, on_epoch=True, prog_bar=True`; then `self.step += 1` (mirrors upstream; note mean-field term is active for the first 50,000 outer training steps, as in code/publication).
- `configure_optimizers`: `opt_g = torch.optim.Adam(self.gen_net.parameters(), lr=self.hparams.lr, betas=tuple(self.hparams.betas), eps=self.hparams.eps)`; `opt_d = torch.optim.AdamW(self.dis_net.parameters(), lr=self.hparams.lr, betas=tuple(self.hparams.betas), eps=self.hparams.eps, weight_decay=self.hparams.weight_decay)`; `sched_d = CosineWarmupScheduler(opt_d, self.hparams.warmup_steps, self.hparams.max_iters)`; `sched_g = CosineWarmupScheduler(opt_g, ...)`; return `[opt_d, opt_g], [sched_d, sched_g]`.
- `_feature_w1(real, fake, mask)`: for each of 4 feature dims, gather valid values `real[...,d][~mask]` and `fake[...,d][~mask]` (same count), `torch.sort(a).values - torch.sort(b).values` abs mean; return list of 4.
- `validation_step(batch, batch_idx)`: unpack; `with torch.no_grad()`: `fake = self._generate(points, mask, cond)`; `w1s = self._feature_w1(points, fake, mask)`; `val_loss = torch.stack(w1s).mean()`; log `val_loss` (`on_epoch=True, prog_bar=True, batch_size=points.shape[0]`) and `val_w1_feature_{i}` (`on_epoch=True`); return `{"loss": val_loss.detach()}`.
- `@torch.inference_mode() def sample_points(self, mask, cond)`: `mask = mask.bool()`; `cond = cond.float()`; if `cond.ndim == 2`: `cond = cond.unsqueeze(1)`; `device = next(self.gen_net.parameters()).device`; `z = torch.randn(mask.shape[0], mask.shape[1], self.n_dim, device=device, dtype=torch.float32)`; `z[mask] = 0`; `return self.gen_net(z.to(next(self.gen_net.parameters()).device), mask.to(device), cond.to(device))`.
- `log_prob`: `raise NotImplementedError("MDMA is a GAN; log_prob needs an external density estimator")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_model.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add calogen/models/mdma/lightning.py calogen/models/mdma/__init__.py tests/test_mdma_model.py
git commit -m "feat(mdma): Lightning WGAN-GP module with masked padding, validation W1, sampling"
```

---

### Task 6: Sampler

**Files:**
- Create: `calogen/sampler/mdma.py`
- Modify: `calogen/sampler/__init__.py`
- Create: `tests/test_mdma_sampling.py`

**Interfaces:**
- Consumes: `MDMAStats`, `MDMAPreprocess` (`from calogen.data.datasets.mdma import ...`), `CaloMDMAModule`.
- Produces: `MDMASampler(model, stats, threshold_mev=THRESHOLD_MEV, device="cuda", batch_size=1000)`, `MDMASampler.from_checkpoint(ckpt_path, stats, threshold_mev=..., device="cuda", batch_size=1000)`, `sample(energy, theta, phi, rng=None) -> {"showers": (B,9,16,45) float32, "hit_count": (B,) int32, "occupied_cells": (B,) int32}`.

- [ ] **Step 1: Write failing tests** in `tests/test_mdma_sampling.py`:

```python
"""Tests for the MDMA point-cloud sampler (stubbed models, real stats table)."""

import numpy as np
import pytest
import torch

from calogen.data.datasets.mdma import HitCountTable, MDMAPreprocess, MDMAStats
from calogen.sampler.mdma import MDMASampler


def _stats(n_low=2, n_high=6, avg=4.0):
    e_fit = np.concatenate([np.linspace(1e3, 2e3, 50), np.linspace(5e4, 1e5, 50)])
    n_fit = np.concatenate([np.full(50, n_low), np.full(50, n_high)])
    table = HitCountTable.fit(e_fit, n_fit, n_bins=2)
    return MDMAStats(
        boxcox_lambda=0.3, energy_mean=5.0, energy_scale=1.0,
        avg_hit_count=avg, n_fit=100, hit_counts=table,
        z_counts=np.full(45, 10, dtype=np.int64),
        alpha_counts=np.full(16, 10, dtype=np.int64),
        r_counts=np.full(9, 10, dtype=np.int64),
    )


class _Stub:
    def __init__(self, fn=None):
        self.fn = fn or (lambda mask, cond: torch.zeros(mask.shape[0], mask.shape[1], 4))
        self.seen = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def sample_points(self, mask, cond):
        self.seen.append((mask.detach().clone(), cond.detach().clone()))
        return self.fn(mask, cond)


def test_sample_uses_table_hit_count_and_conditions():
    stats = _stats()
    model = _Stub()
    sampler = MDMASampler(model, stats, device="cpu")
    E = torch.tensor([[1.5e3], [7.5e4]])
    theta = torch.tensor([[1.5], [1.6]])
    phi = torch.tensor([[0.0], [1.0]])
    out = sampler.sample(E, theta, phi, rng=np.random.default_rng(0))
    assert out["showers"].shape == (2, 9, 16, 45)
    assert out["hit_count"].tolist() == [2, 6]
    assert out["occupied_cells"].tolist() == [0, 0]
    mask, cond = model.seen[0]
    assert mask.shape == (2, 6) and mask.dtype == torch.bool
    assert (~mask).sum(1).tolist() == [2, 6]
    pre = MDMAPreprocess(stats)
    expected = torch.cat(
        [pre.encode_conditions(E, theta, phi),
         torch.tensor([[2.0 / 4.0], [6.0 / 4.0]])], dim=1,
    )
    torch.testing.assert_close(cond, expected)


def test_oracle_roundtrip_preserves_truth_cells_and_R_Phi_Z_order():
    showers = torch.zeros(1, 9, 16, 45)
    showers[0, 2, 5, 7] = 123.0
    showers[0, 8, 15, 44] = 456.0
    table = HitCountTable.fit(np.linspace(1e3, 1e5, 100), np.full(100, 2), n_bins=2)
    stats = MDMAStats(
        boxcox_lambda=0.3, energy_mean=5.0, energy_scale=1.0,
        avg_hit_count=2.0, n_fit=100, hit_counts=table,
        z_counts=np.full(45, 10, dtype=np.int64),
        alpha_counts=np.full(16, 10, dtype=np.int64),
        r_counts=np.full(9, 10, dtype=np.int64),
    )
    pre = MDMAPreprocess(stats, jitter=False)
    encoded = pre.to_point_cloud(showers)[0]

    def oracle(mask, cond):
        out = torch.zeros(mask.shape[0], mask.shape[1], 4)
        out[0, : encoded.shape[0]] = encoded
        return out

    sampler = MDMASampler(_Stub(oracle), stats, device="cpu")
    out = sampler.sample(
        torch.tensor([[5e4]]), torch.tensor([[1.5]]), torch.tensor([[0.2]]),
        rng=np.random.default_rng(0),
    )
    rec = out["showers"][0]
    assert float(rec[2, 5, 7]) == pytest.approx(123.0, rel=1e-4, abs=1e-2)
    assert float(rec[8, 15, 44]) == pytest.approx(456.0, rel=1e-4, abs=1e-2)
    assert int((rec > 0).sum()) == 2
    assert int(out["occupied_cells"][0]) == 2


def test_sample_rejects_mismatched_lengths():
    sampler = MDMASampler(_Stub(), _stats(), device="cpu")
    with pytest.raises(ValueError, match="same length"):
        sampler.sample(torch.ones(2), torch.ones(1), torch.ones(2))
    with pytest.raises(ValueError, match="same length"):
        sampler.sample(torch.ones(0), torch.ones(0), torch.ones(0))


def test_from_checkpoint_with_tiny_module(tmp_path):
    from calogen.models.mdma import CaloMDMAModule

    GEN = dict(n_dim=4, l_dim_gen=8, hidden_gen=16, num_layers_gen=1, heads_gen=2,
               cond_dim=4, cloudnormgen=False, glu=True, L2=True)
    DISC = dict(n_dim=4, l_dim=8, hidden=16, num_layers=1, heads=4, dropout=0.0,
                cond_dim=4, cloudnorm=False, glu=True, L2=True)
    module = CaloMDMAModule(gen_params=GEN, disc_params=DISC, avg_hit_count=4.0)
    ckpt = tmp_path / "mdma.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams),
                "pytorch-lightning_version": "2.6.1"}, ckpt)
    sampler = MDMASampler.from_checkpoint(str(ckpt), _stats(), device="cpu")
    out = sampler.sample(torch.tensor([[1.5e3]]), torch.tensor([[1.5]]), torch.tensor([[0.0]]),
                         rng=np.random.default_rng(0))
    assert out["showers"].shape == (1, 9, 16, 45)
    assert torch.isfinite(out["showers"]).all() and (out["showers"] >= 0).all()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_sampling.py -v`
Expected: FAIL (`ModuleNotFoundError: calogen.sampler.mdma`).

- [ ] **Step 3: Implement `calogen/sampler/mdma.py` and export it**

- `MDMASampler.__init__`: `self.model = model.to(device).eval()`; store `stats`, `threshold_mev`, `device = torch.device(device)`, `batch_size`; `self.pre = MDMAPreprocess(stats, threshold_mev=threshold_mev, jitter=False)`.
- `from_checkpoint`: `model = CaloMDMAModule.load_from_checkpoint(ckpt_path, map_location=device)`; return `cls(model, stats, threshold_mev=threshold_mev, device=device, batch_size=batch_size)`.
- `sample(energy, theta, phi, rng=None)` (decorated `@torch.inference_mode()`):
  - input validation: convert to float tensors, reshape `(-1)`; if any lengths differ or `B == 0` raise `ValueError("energy, theta and phi must have the same length and be non-empty")`; reshape to `(B,1)` for `cond_vector`.
  - `n_np = self.stats.sample_hit_count(E_cpu, rng=rng)`; if `n_np.min() < 1`: raise `ValueError("sampled hit counts must be >= 1")`; `n = torch.from_numpy(n_np.astype(np.int64))`.
  - `base = self.pre.encode_conditions(E_cpu, theta_cpu, phi_cpu)` `(B,3)`; `cond = torch.cat([base, torch.from_numpy(n_np.astype(np.float32)).unsqueeze(1) / self.stats.avg_hit_count], dim=1).to(self.device)`.
  - `max_n = int(n_np.max())`; `mask = torch.arange(max_n, device=self.device).unsqueeze(0) >= torch.from_numpy(n_np).to(self.device).unsqueeze(1)` (True = pad).
  - `points = self.model.sample_points(mask, cond)`; `showers = self.pre.points_to_showers(points, mask)`; `showers = showers.detach().float().cpu()`.
  - `occupied = (showers > 0).sum(dim=(1, 2, 3)).to(torch.int32)`; return `{"showers": showers, "hit_count": torch.from_numpy(n_np.astype(np.int32)), "occupied_cells": occupied}`.
- `calogen/sampler/__init__.py`: add `from calogen.sampler.mdma import MDMASampler` and include in `__all__`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_sampling.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add calogen/sampler/mdma.py calogen/sampler/__init__.py tests/test_mdma_sampling.py
git commit -m "feat(mdma): sampler with empirical hit-count sampling and truth-grid decode"
```

---

### Task 7: Sampling CLI and end-to-end smoke test

**Files:**
- Create: `scripts/sample/sample_mdma.py`
- Create: `tests/test_mdma_script.py`

**Interfaces:**
- Consumes: `CaloMDMADataModule` via config `cfg["data"]["class_path"]`; `MDMASampler.from_checkpoint`; `resize_h5_and_add` in `helper`; `truth_formats`.
- Produces: CLI writing HDF5 with truth dataset names + `<out>.json` report; `report` keys `ckpt`, `config`, `stats`, `out`, `n`, `hit_count_mean`, `occupied_cells_mean`, `E_tot_over_E_inc`, `elapsed_s`, `seed`.

- [ ] **Step 1: Write failing test** in `tests/test_mdma_script.py`:

```python
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _small_h5(path, n, seed):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 9, 16, 45), dtype=np.float32)
    for i in range(n):
        k = 3 + (i % 5)
        flat = rng.choice(9 * 16 * 45, size=k, replace=False)
        s[i].reshape(-1)[flat] = rng.uniform(1.0, 100.0, size=k).astype(np.float32)
    with h5py.File(path, "w") as f:
        f["showers"] = s
        f["incident_energy"] = (np.linspace(1e3, 1e5, n) + rng.uniform(0, 100, n)).astype(np.float32)
        f["incident_theta"] = (1.0 + rng.random(n) * 1.0).astype(np.float32)
        f["incident_phi"] = (-3.0 + rng.random(n) * 6.0).astype(np.float32)


def test_sample_script_end_to_end(tmp_path):
    from calogen.data.data_util import truth_formats
    from calogen.eval.io import load_showers
    from calogen.models.mdma import CaloMDMAModule

    train_h5 = tmp_path / "train.h5"; val_h5 = tmp_path / "val.h5"
    _small_h5(train_h5, 8, 0); _small_h5(val_h5, 8, 1)
    GEN = dict(n_dim=4, l_dim_gen=8, hidden_gen=16, num_layers_gen=1, heads_gen=2,
               cond_dim=4, cloudnormgen=False, glu=True, L2=True)
    DISC = dict(n_dim=4, l_dim=8, hidden=16, num_layers=1, heads=4, dropout=0.0,
                cond_dim=4, cloudnorm=False, glu=True, L2=True)
    module = CaloMDMAModule(gen_params=GEN, disc_params=DISC, avg_hit_count=4.0)
    ckpt = tmp_path / "mdma.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams),
                "pytorch-lightning_version": "2.6.1"}, ckpt)
    cfg = {"data": {
        "class_path": "calogen.data.datamodules.mdma.CaloMDMADataModule",
        "init_args": {
            "data_path": str(train_h5), "val_data_path": str(val_h5),
            "batch_size": 4, "dataset": "lemurs",
            "condition_keys": ["incident_theta", "incident_phi"],
            "val_frac": 0.25, "shuffle": False, "num_workers": 0,
            "cache_mode": "none", "fit_n": 8, "fit_chunk": 8,
            "hit_count_bins": 4, "threshold_mev": 0.015,
        },
    }}
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "samples.hdf5"
    env = {**os.environ, "HDF5_USE_FILE_LOCKING": "FALSE"}
    proc = subprocess.run(
        [sys.executable, "scripts/sample/sample_mdma.py", "--ckpt", str(ckpt),
         "--config", str(cfg_path), "--out", str(out), "--n-generate", "4",
         "--batch-size", "4", "--device", "cpu", "--seed", "7"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    with h5py.File(out, "r") as f:
        assert set(f.keys()) == {"showers", "incident_energy", "incident_theta", "incident_phi"}
        assert f["showers"].shape == (4, 9, 16, 45)
    report = json.loads(out.with_suffix(".json").read_text())
    assert report["n"] == 4
    assert "hit_count_mean" in report and "E_tot_over_E_inc" in report
    s = load_showers(str(out), "gen", truth_formats["lemurs"], threshold_mev=0.015)
    assert s.showers.shape[0] == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_script.py -v`
Expected: FAIL (script missing / `subprocess` non-zero).

- [ ] **Step 3: Implement `scripts/sample/sample_mdma.py`**

Mirror `scripts/sample/sample_calodream.py`:
- argparse: `--ckpt`, `--config/-c` (both required), `--val-file`, `--n-generate`, `--batch-size` (default 1000), `--out` (required), `--seed`, `--device` (default `"cuda"`).
- Set `os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")` before h5py; if `seed` given `torch.manual_seed(seed)`, `np.random.seed(seed)`, and create `rng = np.random.default_rng(seed)` else `rng = None`.
- Load yaml; `data_kwargs = dict(cfg["data"].get("init_args") or {})`; `data_kwargs.update(cache_mode="none", num_workers=0, predict_batch_size=args.batch_size)`; override `val_data_path` if `--val-file`; instantiate via `_class_from_str(cfg["data"]["class_path"])`; `dm.setup()`.
- `sampler = MDMASampler.from_checkpoint(args.ckpt, dm.stats, threshold_mev=dm.threshold_mev, device=args.device, batch_size=args.batch_size)`.
- `truth_format = truth_formats[dm.dataset]`; iterate `dm.test_dataloader()`; break/skip when `n_done >= n_generate`; slice `conditions` to `k = min(batch_len, remaining)`; `E = batch[truth_format.energy_key][:k]`, `theta = batch["incident_theta"][:k]`, `phi = batch["incident_phi"][:k]`; `out = sampler.sample(E, theta, phi, rng=rng)`; write with `resize_h5_and_add` under `truth_format.data_key`, `truth_format.energy_key`, `"incident_theta"`, `"incident_phi"`.
- Accumulate report fields (`stats` summary mean/std/avg_hit_count/n_fit; `n`, `hit_count_mean`, `occupied_cells_mean`, `E_tot_over_E_inc` = sum showers / sum E_inc; `elapsed_s`); tqdm postfix with `E_ratio`, `hits`; JSON report in `finally` at `<out with .json>`, `default=float`.
- `if __name__ == "__main__": main()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_script.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/sample/sample_mdma.py tests/test_mdma_script.py
git commit -m "feat(mdma): sampling CLI with truth-named HDF5 output and JSON report"
```

---

### Task 8: Training config and full-suite check

**Files:**
- Create: `configs/mdma/train_lemurs_fcceeallegro.yaml` (gitignored, environment-local)

**Interfaces:**
- Consumes: `calogen.models.mdma.lightning.CaloMDMAModule`, `calogen.data.datamodules.mdma.CaloMDMADataModule`.

- [ ] **Step 1: Create the config**

```yaml
# MDMA (pure point-cloud WGAN-GP) — LEMURS FCCeeALLEGRO gamma
# Run:
#   HDF5_USE_FILE_LOCKING=FALSE uv run python main.py fit \
#       --config configs/mdma/train_lemurs_fcceeallegro.yaml
seed_everything: 2026

trainer:
  stage_dir: /pscratch/sd/p/pmtuan/mdma_runs
  run_name: fcceeallegro
  accelerator: auto
  devices: 1
  precision: 32
  max_epochs: -1
  # Lightning 2.6 counts global_step per optimizer step. With two optimizers
  # and gen_every=3, 3 outer steps do 4 optimizer steps (3 critic + 1
  # generator), so 4,000,000 optimizer steps = 3,000,000 outer steps, matching
  # the CosineWarmupScheduler max_iters=3,000,000 horizon.
  max_steps: 4000000
  num_sanity_val_steps: 0
  val_check_interval: 10000
  logger:
    - class_path: lightning.pytorch.loggers.CSVLogger
      init_args:
        save_dir: /pscratch/sd/p/pmtuan/mdma_runs/csv_logs
        name: fcceeallegro
    - class_path: calogen.core.wandb.WandbLogger
      init_args:
        stage_dir: /pscratch/sd/p/pmtuan/mdma_runs/wandb
        project: calogen_mdma
        group: lemurs_fcceeallegro
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        monitor: val_loss
        mode: min
        save_top_k: 3
        filename: "{step}-{val_loss:.4f}"
        save_last: true
        save_on_exception: true
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        every_n_train_steps: 100000
        save_top_k: -1
        filename: "step{step:07d}"
    - class_path: lightning.pytorch.callbacks.LearningRateMonitor
      init_args:
        logging_interval: step

model:
  class_path: calogen.models.mdma.lightning.CaloMDMAModule
  init_args:
    gen_params:
      n_dim: 4
      l_dim_gen: 16
      hidden_gen: 128
      num_layers_gen: 4
      heads_gen: 16
      cond_dim: 4
      cloudnormgen: false
      glu: true
      L2: true
    disc_params:
      n_dim: 4
      l_dim: 16
      hidden: 128
      num_layers: 3
      heads: 8
      dropout: 0.0
      cond_dim: 4
      cloudnorm: false
      glu: true
      L2: true
    avg_hit_count: 2715.6
    lr: 1.0e-4
    betas: [0.0, 0.999]
    eps: 1.0e-14
    weight_decay: 0.0
    gen_every: 3
    lambda_gp: 100.0
    mean_field_loss: true
    mean_field_steps: 50000
    warmup_steps: 2000
    max_iters: 3000000

data:
  class_path: calogen.data.datamodules.mdma.CaloMDMADataModule
  init_args:
    data_path: /pscratch/sd/p/pmtuan/lemurs/FCCeeALLEGRO/LEMURS_FCCeeALLEGRO_gamma_100kEvents_1GeV100GeV_GPSflat_train.h5
    val_data_path: /pscratch/sd/p/pmtuan/lemurs/FCCeeALLEGRO/validation/LEMURS_FCCeeALLEGRO_gamma_100kEvents_1GeV100GeV_GPSflat_part10.h5
    batch_size: 64
    dataset: lemurs
    condition_keys: ["incident_theta", "incident_phi"]
    val_frac: 0.01
    shuffle: true
    num_workers: 2
    cache_mode: memmap
    cache_dir: /pscratch/sd/p/pmtuan/mdma_cache/fcceeallegro
    cache_chunk: 10000
    fit_n: 100000
    fit_chunk: 4096
    threshold_mev: 0.015
    hit_count_bins: 40
```

- [ ] **Step 2: Verify config parses and classes resolve**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run python - <<'PY'
import yaml
from calogen.sampler.base import _class_from_str
cfg = yaml.safe_load(open("configs/mdma/train_lemurs_fcceeallegro.yaml"))
assert _class_from_str(cfg["model"]["class_path"]).__name__ == "CaloMDMAModule"
assert _class_from_str(cfg["data"]["class_path"]).__name__ == "CaloMDMADataModule"
print("config ok")
PY`
Expected: `config ok`

- [ ] **Step 3: Run the MDMA test files and full suite**

Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/test_mdma_data.py tests/test_mdma_model.py tests/test_mdma_sampling.py tests/test_mdma_script.py -q`
Expected: all pass.
Run: `HDF5_USE_FILE_LOCKING=FALSE uv run pytest tests/ -q` and compare failures against the pre-existing baseline (deleted `calogen.core.lemurs` / `HDF5Source` signature failures, documented in `AGENTS.md`); MDMA tests must not add new failures.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-12-15-mdma-design.md docs/superpowers/plans/2026-12-15-mdma-implementation.md
git commit -m "docs(mdma): design spec and implementation plan"
```

(Skip committing the gitignored config.)

---

## Self-review notes

- Spec coverage: stats/table (Task 1), representation/decode/collate/dataset (Task 2), datamodule (Task 3), networks (Task 4), WGAN-GP/validation/sampling (Task 5), sampler (Task 6), CLI (Task 7), config/full-suite (Task 8). Excluded upstream knobs (SWA, response loss, rotation augmentation) are marked out-of-scope in the spec.
- Review Focus tests: all-padding/single-hit (`test_padding_does_not_leak_gen_or_disc`, `HitCountTable` min guard), Box-Cox domain (`test_point_cloud_coordinates_and_roundtrip` wild outputs), mask leakage (`test_padding_does_not_leak_gen_or_disc`, `test_gradient_penalty_ignores_padding`), table edges/reproducibility (`test_hit_count_table_fit_sample_reproducible_and_rejects_zero`), axis order (`test_oracle_roundtrip_preserves_truth_cells_and_R_Phi_Z_order`).
- Note: `MDMAPreprocess` is defined in Task 2 but the Task 1 test snippet only uses `MDMAStats`/`HitCountTable`/`fit_stats`; add imports inside the Task 2 test snippet (`torch` imported there).
