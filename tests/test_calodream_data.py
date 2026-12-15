"""Tests for the CaloDREAM data path (faithful to vit4hep@bad2e38)."""

import json
import os

import h5py
import numpy as np
import pytest
import torch

from calogen.data.data_util import truth_formats
from calogen.data.datasets import calodream as cd
from calogen.data.sources import HDF5Source, MemmapSource

R, PHI, Z = 9, 16, 45


# ── fixtures ────────────────────────────────────────────────────────────

def _showers(n, seed=0):
    rng = np.random.default_rng(seed)
    s = (rng.random((n, R, PHI, Z)).astype(np.float32) * 10.0)
    # A random number of leading empty layers per event, so every u column
    # carries real variance (a permanently empty layer would give std == 0).
    empty = rng.integers(0, 4, size=n)
    for i, k in enumerate(empty):
        s[i, :, :, :k] = 0.0
    return s, (1e5 + rng.random(n).astype(np.float32) * 1e5)


def _make_h5(path, n=16, seed=0):
    s, e = _showers(n, seed)
    rng = np.random.default_rng(seed + 1)
    with h5py.File(path, "w") as f:
        f["showers"] = s
        f["incident_energy"] = e
        f["incident_theta"] = 0.9 + rng.random(n).astype(np.float32) * 1.3
        f["incident_phi"] = -3.0 + rng.random(n).astype(np.float32) * 6.0
    return s, e


def _make_memmap(root, n=16, seed=0):
    s, e = _showers(n, seed)
    rng = np.random.default_rng(seed + 1)
    c = np.stack([0.9 + rng.random(n).astype(np.float32) * 1.3,
                  -3.0 + rng.random(n).astype(np.float32) * 6.0], axis=1)
    root.mkdir(parents=True, exist_ok=True)
    np.memmap(root / "x.dat", dtype="float32", mode="w+", shape=s.shape)[:] = s
    np.memmap(root / "e.dat", dtype="float32", mode="w+", shape=e.shape)[:] = e
    np.memmap(root / "c.dat", dtype="float32", mode="w+", shape=c.shape)[:] = c
    meta = {
        "condition_keys": ["incident_theta", "incident_phi"],
        "data_key": "showers",
        "energy_key": "incident_energy",
        "fields": {
            "x": {"file": "x.dat", "shape": list(s.shape), "dtype": "float32"},
            "e": {"file": "e.dat", "shape": list(e.shape), "dtype": "float32"},
            "c": {"file": "c.dat", "shape": list(c.shape), "dtype": "float32"},
        },
    }
    with open(root / "meta.json", "w") as f:
        json.dump(meta, f)
    return MemmapSource(str(root / "meta.json"), truth_formats["lemurs"]), s


@pytest.fixture
def h5_source(tmp_path):
    p = tmp_path / "d.h5"
    showers, energy = _make_h5(p, n=16)
    return HDF5Source(str(p), truth_formats["lemurs"]), showers, energy


def _batch(showers, energy, idx=None):
    idx = np.arange(len(showers)) if idx is None else idx
    rng = np.random.default_rng(7)
    n = len(idx)
    return {
        "showers": torch.from_numpy(showers[idx]).clone(),
        "energy": torch.from_numpy(energy[idx]).reshape(-1, 1).clone(),
        "theta": torch.from_numpy(0.9 + rng.random(n).astype(np.float32) * 1.3).reshape(-1, 1),
        "phi": torch.from_numpy(-3.0 + rng.random(n).astype(np.float32) * 6.0).reshape(-1, 1),
    }


def _preprocess(stage, showers, energy):
    stats = cd.fit_stats(*_source_of(showers, energy))
    return cd.CaloDREAMPreprocess(stage, stats)


def _source_of(showers, energy, tmp=None):
    """Fit needs a source; build a tiny in-memory stand-in."""
    class _S:
        def __init__(self):
            self._s, self._e = showers, energy
        def __len__(self):
            return len(self._s)
        def read_rows(self, idx, condition_keys=None):
            return {"showers": self._s[idx], "energies": self._e[idx],
                    "conditions": np.zeros((len(idx), 0), dtype=np.float32)}
    s = _S()
    return s, np.arange(len(showers))


# ── Task 1: stats + cache ───────────────────────────────────────────────

def test_fit_matches_upstream(h5_source):
    from vit4hep.experiments.lemurs.transforms import (
        LEMURSExclusiveLogitTransform, LEMURSGlobalStandardizeFromFile,
        LEMURSNormalizeByElayer, LEMURSStandardizeUsFromFile)

    source, showers, energy = h5_source
    stats = cd.fit_stats(source, np.arange(len(showers)))

    d = {"showers": torch.from_numpy(showers).clone(),
         "incident_energy": torch.from_numpy(energy).reshape(-1, 1).clone()}
    d = LEMURSNormalizeByElayer()(d)
    d = LEMURSExclusiveLogitTransform(cd.DELTA, True)(d)
    d2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()}

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        g = LEMURSGlobalStandardizeFromFile(model_dir=td)
        g(d)
        u = LEMURSStandardizeUsFromFile(n_us=Z, model_dir=td)
        u(d2)

    assert float(g.mean) == pytest.approx(stats.mean, rel=1e-5)
    assert float(g.std) == pytest.approx(stats.std, rel=1e-5)
    np.testing.assert_allclose(u.mean_u.numpy(), stats.mean_u, rtol=1e-5)
    np.testing.assert_allclose(u.std_u.numpy(), stats.std_u, rtol=1e-5)


def test_cache_hit_skips_fit(h5_source, tmp_path, monkeypatch):
    source, showers, _ = h5_source
    idx = np.arange(len(showers))
    calls = {"n": 0}
    real = cd.fit_stats

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(cd, "fit_stats", counting)
    a = cd.load_or_fit_stats(source, idx, cache_dir=str(tmp_path))
    b = cd.load_or_fit_stats(source, idx, cache_dir=str(tmp_path))
    assert calls["n"] == 1
    assert a.mean == pytest.approx(b.mean)
    np.testing.assert_allclose(a.mean_u, b.mean_u)


def test_cache_key_changes_with_n_fit(h5_source):
    source, _, _ = h5_source
    assert cd.stats_cache_key(source, 8) != cd.stats_cache_key(source, 9)


def test_corrupt_cache_raises(h5_source, tmp_path):
    source, showers, _ = h5_source
    idx = np.arange(len(showers))
    key = cd.stats_cache_key(source, len(idx))
    path = tmp_path / f"calodream_stats_{key}.npz"
    np.savez(path, nonsense=np.zeros(3))
    with pytest.raises(ValueError, match="corrupt|missing"):
        cd.load_or_fit_stats(source, idx, cache_dir=str(tmp_path))


def test_fit_more_events_than_source_raises(h5_source):
    source, showers, _ = h5_source
    with pytest.raises(ValueError):
        cd.fit_stats(source, np.arange(len(showers) + 5))


# ── Task 2: preprocess ──────────────────────────────────────────────────

def test_preprocess_shapes(h5_source):
    source, showers, energy = h5_source
    b = _batch(showers, energy)
    stats = cd.fit_stats(source, np.arange(len(showers)))
    shape = cd.CaloDREAMPreprocess("shape", stats)(b)
    energy_out = cd.CaloDREAMPreprocess("energy", stats)(b)
    assert shape["x"].shape == (len(showers), R, PHI, Z)
    assert shape["c"].shape == (len(showers), Z + 3 + 5)
    assert energy_out["x"].shape == (len(showers), Z)
    assert energy_out["c"].shape == (len(showers), 3)


def test_u_matches_closed_form(h5_source):
    source, showers, energy = h5_source
    stats = cd.fit_stats(source, np.arange(len(showers)))
    out = cd.CaloDREAMPreprocess("energy", stats)(_batch(showers, energy))

    s = showers.astype(np.float64)
    e = energy.astype(np.float64)[:, None]
    lay = s.sum(axis=(1, 2))
    rem = np.cumsum(lay[:, ::-1], axis=1)[:, ::-1]
    u = np.concatenate([lay.sum(1, keepdims=True) / e,
                        lay[:, :-1] / (rem[:, :-1] + 1e-10)], axis=1)
    z = np.log((u * (1 - 2 * cd.DELTA) + cd.DELTA) / (1 - (u * (1 - 2 * cd.DELTA) + cd.DELTA)))
    expected = (z - stats.mean_u) / stats.std_u
    np.testing.assert_allclose(out["x"].numpy(), expected, atol=1e-4)


def test_preprocess_does_not_mutate_input(h5_source):
    source, showers, energy = h5_source
    stats = cd.fit_stats(source, np.arange(len(showers)))
    b = _batch(showers, energy)
    before = b["showers"].clone()
    cd.CaloDREAMPreprocess("shape", stats)(b)
    assert torch.equal(b["showers"], before)


def test_empty_layers_finite(h5_source):
    source, showers, energy = h5_source
    stats = cd.fit_stats(source, np.arange(len(showers)))
    for stage in ("shape", "energy"):
        out = cd.CaloDREAMPreprocess(stage, stats)(_batch(showers, energy))
        assert torch.isfinite(out["x"]).all()
        assert torch.isfinite(out["c"]).all()


# ── Task 3: dataset ─────────────────────────────────────────────────────

def test_dataset_shapes_hdf5(h5_source):
    source, showers, energy = h5_source
    idx = np.arange(len(showers))
    stats = cd.fit_stats(source, idx)
    for stage, width in (("shape", (R, PHI, Z)), ("energy", (Z,))):
        ds = cd.CaloDREAMDataset(source, idx, cd.CaloDREAMPreprocess(stage, stats))
        batch = ds.__getitems__([0, 1, 2])
        assert len(batch) == 3
        assert batch[0]["x"].shape == width
        assert batch[0]["c"].shape == ((Z + 3 + 5) if stage == "shape" else 3,)


def test_dataset_memmap(tmp_path):
    source, showers = _make_memmap(tmp_path / "cache")
    before = np.array(showers)
    idx = np.arange(len(showers))
    stats = cd.fit_stats(source, idx)
    ds = cd.CaloDREAMDataset(source, idx, cd.CaloDREAMPreprocess("shape", stats))
    out = ds.__getitems__([0, 1])
    assert out[0]["x"].shape == (R, PHI, Z)
    np.testing.assert_array_equal(showers, before)


# ── Task 4: datamodule ──────────────────────────────────────────────────

from calogen.data.datamodules.calodream import CaloDREAMDataModule  # noqa: E402


def _h5(tmp_path, n=64):
    p = tmp_path / "dm.h5"
    if not p.exists():
        _make_h5(p, n=n)
    return p


@pytest.mark.parametrize("stage,width", [("shape", (R, PHI, Z)), ("energy", (Z,))])
def test_datamodule_batch_shapes(tmp_path, stage, width):
    p = _h5(tmp_path)
    dm = CaloDREAMDataModule(str(p), str(p), batch_size=8, stage=stage,
                             val_frac=0.25, fit_n=48, fit_chunk=16)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["x"].shape == (8, *width)
    assert batch["c"].shape == (8, (Z + 3 + 5) if stage == "shape" else 3)
    assert torch.isfinite(batch["x"]).all() and torch.isfinite(batch["c"]).all()
    assert dm.num_train_samples == 48


def test_datamodule_memmap_same_stats(tmp_path):
    p = _h5(tmp_path)
    kw = dict(batch_size=8, stage="shape", val_frac=0.25, fit_n=48)
    plain = CaloDREAMDataModule(str(p), str(p), cache_mode="none", **kw)
    cached = CaloDREAMDataModule(str(p), str(p), cache_mode="memmap",
                                 cache_dir=str(tmp_path / "cache"), **kw)
    plain.setup()
    cached.setup()
    assert plain.stats.mean == cached.stats.mean
    np.testing.assert_array_equal(plain.stats.mean_u, cached.stats.mean_u)
    batch = next(iter(cached.train_dataloader()))
    assert batch["x"].shape == (8, R, PHI, Z)


def test_datamodule_stats_cached(tmp_path, monkeypatch):
    p = _h5(tmp_path)
    cache = tmp_path / "cache"
    calls = {"n": 0}
    real = cd.fit_stats

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(cd, "fit_stats", counting)
    for _ in range(2):
        dm = CaloDREAMDataModule(str(p), str(p), batch_size=8, stage="shape",
                                 val_frac=0.25, fit_n=48, cache_dir=str(cache))
        dm.setup()
    assert calls["n"] == 1
    assert any(f.startswith("calodream_stats_") for f in os.listdir(cache))


def test_datamodule_rejects_bad_stage(tmp_path):
    p = _h5(tmp_path)
    with pytest.raises(ValueError, match="stage"):
        CaloDREAMDataModule(str(p), str(p), batch_size=2, stage="nope")


# ── Task 0/1: raw keys + sampling direction ─────────────────────────────

def test_batch_ships_truth_format_keys(h5_source):
    source, showers, energy = h5_source
    idx = np.arange(len(showers))
    stats = cd.fit_stats(source, idx)
    ds = cd.CaloDREAMDataset(source, idx, cd.CaloDREAMPreprocess("shape", stats))
    out = ds.__getitems__([0, 1])
    for key in ("x", "c", "incident_energy", "incident_theta", "incident_phi"):
        assert key in out[0], key
    rows = source.read_rows(np.array([0, 1]), condition_keys=list(cd.CONDITION_KEYS))
    assert out[0]["incident_energy"].item() == pytest.approx(float(energy[0]), rel=1e-6)
    assert out[0]["incident_theta"].item() == pytest.approx(float(rows["conditions"][0, 0]), rel=1e-6)
    assert out[0]["incident_phi"].item() == pytest.approx(float(rows["conditions"][0, 1]), rel=1e-6)


def test_u_to_shape_space_matches_direct(h5_source):
    source, showers, energy = h5_source
    stats = cd.fit_stats(source, np.arange(len(showers)))
    batch = _batch(showers, energy)
    u_energy = cd.CaloDREAMPreprocess("energy", stats)(batch)["x"]
    u_shape = cd.CaloDREAMPreprocess("shape", stats)(batch)["c"][:, :Z]
    pred = cd.CaloDREAMPreprocess("shape", stats).u_to_shape_space(u_energy)
    np.testing.assert_allclose(pred.numpy(), u_shape.numpy(), rtol=1e-5, atol=1e-5)


def test_inverse_x_roundtrip(h5_source):
    source, showers, energy = h5_source
    pre = cd.CaloDREAMPreprocess("shape", cd.fit_stats(source, np.arange(len(showers))))
    batch = _batch(showers, energy)
    fwd = pre(batch)
    rec = pre.inverse_x(fwd["x"], fwd["c"][:, :Z], batch["energy"])
    assert rec.shape == showers.shape
    np.testing.assert_allclose(rec.numpy(), showers, atol=1e-2, rtol=0)


def test_u0_outside_counts(h5_source):
    source, showers, _ = h5_source
    stats = cd.fit_stats(source, np.arange(len(showers)))
    pre = cd.CaloDREAMPreprocess("shape", stats)
    u = torch.zeros(4, Z)
    u[0, 0] = (-stats.mean - cd.LOGIT_FLOOR - 1.0) / stats.std
    u[1, 0] = (cd.LOGIT_FLOOR - stats.mean + 1.0) / stats.std
    assert pre.u0_outside(u) == 2
