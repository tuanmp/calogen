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
