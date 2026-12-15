"""Tests for the two-stage CaloDREAM sampler (stubbed networks, real stats)."""

import numpy as np
import pytest
import torch

from calogen.data.datasets.calodream import CaloDREAMStats
from calogen.sampler.calodream import CaloDREAMSampler

N_LAYERS = 45


def _stats(mean=-5.12, std=1.65):
    return CaloDREAMStats(
        mean=mean,
        std=std,
        mean_u=np.zeros(N_LAYERS),
        std_u=np.ones(N_LAYERS),
        n=1000,
    )


class _Stub:
    """Minimal stand-in for CaloDREAMModule."""

    def __init__(self, stage, fn, label=(0.0, 0.0, 0.0, 0.0, 1.0)):
        self.stage = stage
        self._fn = fn
        self.hparams = {"label_vector": label}
        self.seen = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def sample_batch(self, c):
        self.seen.append(c.detach().clone())
        return self._fn(c)

    def to_data_layout(self, x):
        # same as CaloDREAMModule.to_data_layout for the shape stage
        return x.squeeze(1).permute(0, 3, 2, 1)


def _make_sampler(u_energy, shape_fn=None, stats=None):
    n = u_energy.shape[0]
    shape_fn = shape_fn or (lambda c: torch.zeros(len(c), 1, N_LAYERS, 16, 9))
    energy = _Stub("energy", lambda c: u_energy)
    shape = _Stub("shape", shape_fn)
    sampler = CaloDREAMSampler(energy, shape, stats or _stats(), device="cpu")
    return sampler, energy, shape


def test_rejects_wrong_stage():
    stats = _stats()
    with pytest.raises(ValueError, match="energy"):
        CaloDREAMSampler(_Stub("shape", lambda c: c), _Stub("shape", lambda c: c), stats, device="cpu")
    with pytest.raises(ValueError, match="shape"):
        CaloDREAMSampler(_Stub("energy", lambda c: c), _Stub("energy", lambda c: c), stats, device="cpu")


def test_join_uses_shape_encoding():
    n = 5
    cond = torch.randn(n, 3)
    energy = torch.full((n, 1), 5.0e4)
    u_energy = torch.randn(n, N_LAYERS)
    sampler, _, shape = _make_sampler(u_energy)

    sampler.sample(cond, energy)

    assert len(shape.seen) == 1
    cond53 = shape.seen[0]
    assert cond53.shape == (n, N_LAYERS + 3 + 5)

    u_shape = sampler.pre.u_to_shape_space(u_energy)
    torch.testing.assert_close(cond53[:, :N_LAYERS], u_shape)
    torch.testing.assert_close(cond53[:, N_LAYERS:N_LAYERS + 3], cond)
    torch.testing.assert_close(
        cond53[:, N_LAYERS + 3:], sampler.label.expand(n, -1)
    )


def test_returns_physical_showers():
    n = 3
    cond = torch.randn(n, 3)
    energy = torch.full((n, 1), 5.0e4)
    sampler, _, _ = _make_sampler(torch.randn(n, N_LAYERS))

    out = sampler.sample(cond, energy)

    assert out["showers"].shape == (n, 9, 16, 45)
    assert torch.isfinite(out["showers"]).all()
    assert (out["showers"] >= 0).all()
    assert isinstance(out["u0_outside"], int)


def test_u0_outside_is_counted_not_clipped():
    n = 2
    cond = torch.randn(n, 3)
    energy = torch.full((n, 1), 5.0e4)
    u_energy = torch.zeros(n, N_LAYERS)
    # u0 far above the ceiling after the affine -> z0 > LOGIT_FLOOR
    u_energy[0, 0] = 50.0
    sampler, _, shape = _make_sampler(u_energy)

    out = sampler.sample(cond, energy)

    assert out["u0_outside"] == 1
    # the value is passed through, not corrected
    u_shape = sampler.pre.u_to_shape_space(u_energy)
    torch.testing.assert_close(shape.seen[0][0, 0], u_shape[0, 0])


def test_rejects_bad_condition_shape():
    sampler, _, _ = _make_sampler(torch.randn(2, N_LAYERS))
    with pytest.raises(ValueError, match="conditions"):
        sampler.sample(torch.randn(2, 4), torch.ones(2, 1))
