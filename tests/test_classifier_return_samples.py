"""``get_input_from_batch(return_samples=True)`` and outlier writing.

The four shower-space classifiers expose the exact truth‖generated arrays
that were scored, so diagnostics can save them.  These tests pin that
contract and the on-disk layout written by
``scripts/caloinn-nce/score-outliers.py`` without needing a real generator.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

torch.set_default_dtype(torch.float32)

from calogen.classifiers.caloinn.shower_nce import (
    HLFShowerNCE,
    InternalShowerNCE,
    LemursPhysicalShowerNCE,
)
from calogen.data.data_util import TruthFormat

_HERE = os.path.dirname(os.path.abspath(__file__))
_XML = os.path.join(_HERE, "..", "configs", "binning_lemurs_fcceeallegro.xml")
_CELLS = 9 * 16 * 45
_N_LAYERS = 45
_DIM = _CELLS + _N_LAYERS


class _StubGenerator:
    """Minimal stand-in for a CaloINN generator (no parameters)."""

    def __init__(self, layer_boundaries):
        self.layer_boundaries = layer_boundaries
        self.last_conditions = None

    def eval(self):
        return self

    def conditional_generate(self, incident_energies, conditions=None, measure_gen_time=False):
        if conditions is None:
            self.last_conditions = incident_energies
        else:
            self.last_conditions = torch.cat([incident_energies, conditions], dim=1)
        # (B, 1, D) matches CaloINNLightningModule.conditional_generate
        return torch.zeros(
            (self.last_conditions.shape[0], 1, _DIM),
            dtype=self.last_conditions.dtype,
            device=self.last_conditions.device,
        )

    def post_process_decoded(self, x, c):
        zeros = torch.zeros((x.shape[0], 9 * 16), dtype=x.dtype, device=x.device)
        return {f"layer_{i}": zeros + 0.5 for i in range(len(self.layer_boundaries) - 1)}


def _instance(cls, layer_boundaries):
    module = object.__new__(cls)
    module.generator = _StubGenerator(layer_boundaries)
    return module


def _load_script_module():
    path = Path(_HERE).parents[0] / "scripts" / "caloinn-nce" / "score-outliers.py"
    sys.path.insert(0, str(path.parents[1] / "sample"))
    spec = importlib.util.spec_from_file_location("score_outliers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_internal_shower_nce_returns_scored_samples():
    boundaries = np.arange(0, _CELLS + 1, 9 * 16)
    clf = _instance(InternalShowerNCE, boundaries)
    clf.convert_func = lambda X, c: (X, c, torch.ones((X.shape[0], 1), dtype=X.dtype))

    x_truth = torch.full((3, _DIM), 0.25)
    c = torch.full((3, 1), 50.0)

    out = clf.get_input_from_batch((x_truth, c), return_samples=True)
    assert len(out) == 4
    _, y, _, extra = out
    assert extra["space"] == "internal"
    assert extra["samples"].shape == (6, _DIM)
    # truth rows first, then generated rows — the order ``y`` is built in
    assert torch.equal(extra["samples"][:3], x_truth)
    assert torch.equal(y[:3], torch.ones(3, 1))
    assert torch.equal(y[3:], torch.zeros(3, 1))
    assert extra["c"].shape == (6, 1)
    # the default call keeps the 3-tuple contract
    assert len(clf.get_input_from_batch((x_truth, c))) == 3


def test_hlf_shower_nce_returns_scored_samples():
    boundaries = np.arange(0, _CELLS + 1, 9 * 16)
    clf = _instance(HLFShowerNCE, boundaries)
    clf.convert_func = lambda X, c: (X, c, torch.ones((X.shape[0], 2), dtype=X.dtype))

    x_truth = torch.full((2, _DIM), 0.5)
    c = torch.full((2, 1), 30.0)

    _, _, _, extra = clf.get_input_from_batch((x_truth, c), return_samples=True)
    assert extra["space"] == "internal"
    assert torch.equal(extra["samples"][:2], x_truth)


def test_physical_shower_nce_returns_physical_mev_samples():
    boundaries = np.arange(0, _CELLS + 1, 9 * 16)
    clf = _instance(LemursPhysicalShowerNCE, boundaries)
    clf.noise_amplifier = 1
    clf.convert_func = lambda X, c: X

    x_truth_mev = torch.full((2, _CELLS), 10.0)
    e_mev = torch.tensor([[50_000.0], [20_000.0]])
    batch = {"x": x_truth_mev, "e": e_mev, "c": torch.zeros((2, 0))}

    _, y, _, extra = clf.get_input_from_batch(batch, return_samples=True)
    assert extra["space"] == "physical_mev"
    assert extra["samples"].shape == (4, _CELLS)
    assert torch.equal(extra["samples"][:2], x_truth_mev)  # truth rows untouched
    assert torch.equal(extra["c"], e_mev.repeat(2, 1))     # conditions stay in MeV
    assert torch.equal(y[:2], torch.ones(2, 1))


def test_outlier_sink_writes_input_file_layout(tmp_path):
    if not os.path.isfile(_XML):
        pytest.skip("LEMURS binning XML not available")

    rng = np.random.RandomState(0)
    showers = rng.gamma(0.5, 10.0, size=(4, 9, 16, 45)).astype(np.float32)
    energies = np.array([1_000.0, 5_000.0, 50_000.0, 100_000.0], dtype=np.float32)
    source = tmp_path / "truth.h5"
    with h5py.File(source, "w") as f:
        f.create_dataset("showers", data=showers)
        f.create_dataset("incident_energy", data=energies)

    mod = _load_script_module()
    fmt = TruthFormat.detect_from_file(str(source))
    sink = mod.OutlierSink(
        tmp_path, clf=None, truth_format=fmt, layer_boundaries=None,
        min_score=0.0, max_score=1.0, mode="inside",
    )
    flat = fmt.flatten_showers(showers)
    scores = torch.tensor([0.1, 0.2, 0.75, 0.9])
    labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
    try:
        sink.add(torch.from_numpy(flat), torch.from_numpy(energies).reshape(-1, 1),
                 scores, labels, "physical_mev")
    finally:
        sink.close()

    assert sink.counts == {"truth": 2, "gen": 2}
    with h5py.File(tmp_path / "outliers_truth.h5", "r") as f:
        np.testing.assert_array_equal(f["showers"][:], showers[:2])
        np.testing.assert_array_equal(f["incident_energy"][:], energies[:2])
        np.testing.assert_array_equal(f["scores"][:], scores[:2].numpy())
        np.testing.assert_array_equal(f["label"][:], labels[:2].numpy())
        assert f.attrs["mode"] == "inside"
    with h5py.File(tmp_path / "outliers_gen.h5", "r") as f:
        np.testing.assert_array_equal(f["showers"][:], showers[2:])
        np.testing.assert_array_equal(f["incident_energy"][:], energies[2:])
