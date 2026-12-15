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
    torch.testing.assert_close(base[:, 1], torch.zeros(2), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(base[:, 2], torch.tensor([0.0, 1.0]), rtol=1e-5, atol=1e-5)
    cond = pre.cond_vector(e, th, ph, torch.tensor([100, 25]))
    torch.testing.assert_close(cond[:, 3], torch.tensor([2.0, 0.5]), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(cond[:, :3], base)


def test_decode_energy_finite_for_all_lambda_branches():
    from dataclasses import replace

    z = torch.tensor([-1e4, -10.0, -1.0, 0.0, 1.0, 10.0, 1e4])
    for lam in (0.0, 0.3, -0.2):
        pre = md.MDMAPreprocess(replace(_stats(), boxcox_lambda=lam))
        out = pre.decode_energy(z)
        assert out.dtype == z.dtype
        assert torch.isfinite(out).all(), lam
        assert (out >= 0).all(), lam
        assert (out <= md.MAX_DECODE_ENERGY_MEV).all(), lam


def test_mdma_collate_zero_hit_event_padding():
    showers = torch.zeros(2, R, PHI, Z)
    showers[1, 2, 5, 7] = 100.0
    pre = md.MDMAPreprocess(_stats(), jitter=False)
    samples = pre(
        {
            "showers": showers,
            "energy": torch.tensor([[1e3], [2e3]]),
            "theta": torch.tensor([[1.5], [1.5]]),
            "phi": torch.tensor([[0.0], [0.1]]),
        }
    )
    assert samples[0]["points"].shape == (0, 4)
    collated = md.mdma_collate([samples[0], samples[1]])
    assert collated["points"].shape == (2, 1, 4)
    assert collated["mask"].shape == (2, 1)
    assert collated["mask"][0].all()
    assert (~collated["mask"][1]).all()
    assert (collated["points"][collated["mask"]] == 0).all()
    empty = md.mdma_collate([samples[0], samples[0]])
    assert empty["points"].shape == (2, 1, 4)
    assert empty["mask"].all()
    assert (empty["points"] == 0).all()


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
    torch.testing.assert_close(rec2[0, 2, 5, 7], torch.tensor(150.0, dtype=torch.float32), rtol=1e-4, atol=1e-2)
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


def test_datamodule_predict_dataloader_uses_mdma_collate(tmp_path):
    from calogen.data.datamodules.mdma import CaloMDMADataModule

    tr = tmp_path / "train.h5"; va = tmp_path / "val.h5"
    _make_h5(tr, n=16, seed=0); _make_h5(va, n=8, seed=5)
    dm = CaloMDMADataModule(
        str(tr), str(va), batch_size=4, val_frac=0.25, shuffle=False,
        cache_mode="none", fit_n=8, fit_chunk=8, hit_count_bins=4, num_workers=0,
        predict_batch_size=4,
    )
    dm.setup()
    loaders = dm.predict_dataloader()
    assert isinstance(loaders, list) and len(loaders) == 1
    batch = next(iter(loaders[0]))
    for key in ("points", "mask", "cond"):
        assert key in batch
    assert batch["points"].shape[0] == 4
    assert batch["points"].shape[-1] == 4
    assert batch["points"].ndim == 3
    assert batch["mask"].shape == batch["points"].shape[:2]
    assert batch["cond"].shape == (4, 4)
    dm.predict_multiplier = 2
    assert len(dm.predict_dataloader()) == 2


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
