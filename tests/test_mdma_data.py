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
