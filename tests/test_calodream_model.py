"""Tests for the CaloDREAM model: patchify, CFM objective, Lightning wrapper."""

import lightning as L
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from calogen.models.calodream import CaloDREAMModule, ShapeCFM, build_net

ENERGY_NET = dict(
    dims_in=45, dims_c=3, dim_embedding=64, nhead=4, num_encoder_layers=1,
    num_decoder_layers=1, dim_feedforward=64, dropout=0.0, activation="relu",
    embeds=False, encode_t_scale=30, encode_t_dim=64,
)
SHAPE_NET = dict(
    dim=3, condition_dim=53, hidden_dim=48, out_channels=1, depth=1, num_heads=4,
    mlp_ratio=2, attn_drop=0.0, proj_drop=0.0, pos_embedding_coords="cylindrical",
    temperature=10000, learn_pos_embed=True, causal_attn=False, checkpoint_grads=False,
    num_patches=[[15, 1, 9]], patch_dim=48, use_torch_sdpa=True, use_rotary_emb=False,
)
FAST_ODE = {"method": "euler", "options": {"step_size": 0.5}}


def _shape_cfm():
    return ShapeCFM(
        build_net("shape", SHAPE_NET), patch_shape=[3, 16, 1], in_channels=1,
        shape=[45, 16, 9], odeint_kwargs=FAST_ODE,
    )


def _reference_patches(x, patch_shape):
    """Slow, obviously-correct 'b (l a r) (p1 p2 p3 c)' patchify."""
    b, c, n1, n2, n3 = x.shape
    p1, p2, p3 = patch_shape
    out = []
    for i in range(b):
        patches = []
        for l in range(n1 // p1):
            for a in range(n2 // p2):
                for r in range(n3 // p3):
                    block = x[i, :, l * p1:(l + 1) * p1, a * p2:(a + 1) * p2, r * p3:(r + 1) * p3]
                    patches.append(block.permute(1, 2, 3, 0).reshape(-1))
        out.append(torch.stack(patches))
    return torch.stack(out)


def test_patchify_matches_reference():
    cfm = _shape_cfm()
    x = torch.randn(2, 1, 45, 16, 9)
    got = cfm.to_patches(x)
    want = _reference_patches(x, (3, 16, 1))
    assert got.shape == (2, 135, 48)
    torch.testing.assert_close(got, want)


def test_patch_roundtrip():
    cfm = _shape_cfm()
    x = torch.randn(2, 1, 45, 16, 9)
    torch.testing.assert_close(cfm.from_patches(cfm.to_patches(x)), x)


def test_patch_shape_must_divide_grid():
    with pytest.raises(ValueError, match="divisible"):
        ShapeCFM(build_net("shape", SHAPE_NET), patch_shape=[4, 16, 1],
                 shape=[45, 16, 9], odeint_kwargs=FAST_ODE)


@pytest.mark.parametrize("stage", ["energy", "shape"])
def test_velocity_loss_is_finite(stage):
    if stage == "energy":
        module = CaloDREAMModule(stage="energy", net_params=ENERGY_NET, shape=[45],
                                 odeint_kwargs=FAST_ODE, iterations=10)
        batch = {"x": torch.randn(2, 45), "c": torch.randn(2, 3)}
    else:
        module = CaloDREAMModule(stage="shape", net_params=SHAPE_NET, shape=[45, 16, 9],
                                 patch_shape=[3, 16, 1], odeint_kwargs=FAST_ODE,
                                 iterations=10)
        batch = {"x": torch.randn(2, 9, 16, 45), "c": torch.randn(2, 53)}
    x, c = module._unpack(batch)
    loss = module._velocity_loss(x, c)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in module.parameters())


def test_shape_layout_roundtrip():
    module = CaloDREAMModule(stage="shape", net_params=SHAPE_NET, shape=[45, 16, 9],
                             patch_shape=[3, 16, 1], odeint_kwargs=FAST_ODE, iterations=10)
    x = torch.randn(2, 9, 16, 45)
    assert module.to_data_layout(module._unpack({"x": x, "c": torch.zeros(2, 53)})[0]).shape \
        == (2, 9, 16, 45)


def test_sample_batch_shapes():
    module = CaloDREAMModule(stage="shape", net_params=SHAPE_NET, shape=[45, 16, 9],
                             patch_shape=[3, 16, 1], odeint_kwargs=FAST_ODE, iterations=10)
    out = module.sample_batch(torch.randn(3, 53))
    assert out.shape == (3, 1, 45, 16, 9)
    assert torch.isfinite(out).all()


def test_bad_stage_raises():
    with pytest.raises(ValueError, match="stage"):
        CaloDREAMModule(stage="nope", net_params=ENERGY_NET, shape=[45])


def test_unpack_ignores_extra_batch_keys():
    module = CaloDREAMModule(stage="energy", net_params=ENERGY_NET, shape=[45], iterations=10)
    full = {"x": torch.randn(2, 45), "c": torch.randn(2, 3),
            "incident_energy": torch.randn(2, 1), "incident_theta": torch.randn(2, 1)}
    x, c = module._unpack(full)
    assert x.shape == (2, 45) and c.shape == (2, 3)
    # backward compatible with the minimal batch
    x, c = module._unpack({"x": torch.randn(2, 45), "c": torch.randn(2, 3)})
    assert x.shape == (2, 45) and c.shape == (2, 3)


class _BatchDS(Dataset):
    def __init__(self, x, c):
        self.x, self.c = x, c

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"x": self.x[i], "c": self.c[i]}


def test_trainer_runs_two_steps():
    module = CaloDREAMModule(stage="energy", net_params=ENERGY_NET, shape=[45],
                             odeint_kwargs=FAST_ODE, iterations=10, lr=1e-3)
    loader = DataLoader(_BatchDS(torch.randn(8, 45), torch.randn(8, 3)), batch_size=4)
    trainer = L.Trainer(
        max_steps=2, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
        limit_val_batches=0,
    )
    trainer.fit(module, train_dataloaders=loader)
    loss = trainer.callback_metrics.get("train_loss")
    assert loss is not None and torch.isfinite(loss)
    assert trainer.global_step == 2
