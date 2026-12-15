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


def test_all_padded_row_finite_and_zeroed():
    gen, disc = _models()
    torch.manual_seed(0)
    x = torch.randn(2, 5, 4)
    mask = torch.tensor([[True] * 5, [False] * 3 + [True] * 2])
    x[mask] = 0.0
    cond = torch.randn(2, 1, 4)
    out = gen(x, mask, cond)
    assert torch.isfinite(out).all()
    assert (out[0] == 0).all() and (out[mask] == 0).all()
    score, mf = disc(out, mask, cond)
    assert torch.isfinite(score).all() and torch.isfinite(mf).all()
    assert (score[0] == 0).all() and (mf[0] == 0).all()
    disc_std = Disc(**{**DISC, "L2": False})
    disc_std.avg_n = 100.0
    disc_std.eval()
    s2, m2 = disc_std(out, mask, cond)
    assert torch.isfinite(s2).all() and torch.isfinite(m2).all()
    assert (s2[0] == 0).all() and (m2[0] == 0).all()
    module = _module()
    mask_all = torch.ones(2, 5, dtype=torch.bool)
    pts = module.sample_points(mask_all, torch.randn(2, 4))
    assert torch.isfinite(pts).all() and (pts == 0).all()


def test_multihead_l2_attention_shapes_and_mask():
    attn = MultiheadL2Attention(16, 4)
    attn.eval()  # freeze spectral-norm power-iteration buffers
    q = torch.randn(2, 1, 16)  # mean-field query length 1
    k = torch.randn(2, 5, 16)
    mask = torch.tensor([[False] * 3 + [True] * 2, [False] * 5 + [True] * 0])
    out, _ = attn(q, k, k, key_padding_mask=mask)
    assert out.shape == (2, 1, 16) and torch.isfinite(out).all()
    k2 = k.clone(); k2[mask] = 1e3
    out2, _ = attn(q, k2, k2, key_padding_mask=mask)
    torch.testing.assert_close(out, out2, atol=1e-5, rtol=1e-5)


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
    # prime and freeze legacy spectral-norm buffers, and reuse the same alpha
    with torch.no_grad():
        for _ in range(5):
            module.dis_net(real, mask, cond)
    module.dis_net.eval()
    fake = real + 0.1 * torch.randn_like(real)
    torch.manual_seed(2); gp1 = module._gradient_penalty(real, fake, mask, cond)
    assert torch.isfinite(gp1)
    fake2 = fake.clone(); fake2[mask] = 1e3
    real2 = real.clone(); real2[mask] = -1e3
    torch.manual_seed(2); gp2 = module._gradient_penalty(real2, fake2, mask, cond)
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


def test_gradient_penalty_and_feature_w1_all_padded():
    module = _module()
    torch.manual_seed(1)
    batch = {
        "points": torch.randn(2, 5, 4),
        "mask": torch.tensor([[True] * 5, [False] * 3 + [True] * 2]),
        "cond": torch.randn(2, 4),
    }
    real, mask, cond = module._unpack(batch)
    with torch.no_grad():
        for _ in range(5):
            module.dis_net(real, mask, cond)
    module.dis_net.eval()
    fake = real + 0.1 * torch.randn_like(real)
    gp = module._gradient_penalty(real, fake, mask, cond)
    assert torch.isfinite(gp)
    gp.backward()
    assert all(
        torch.isfinite(p.grad).all()
        for p in module.dis_net.parameters()
        if p.grad is not None
    )
    module.dis_net.zero_grad()
    mask_all = torch.ones(2, 5, dtype=torch.bool)
    real_p = real.detach().clone()
    real_p[mask_all] = 0
    fake_p = fake.detach().clone()
    fake_p[mask_all] = 0
    gp0 = module._gradient_penalty(real_p, fake_p, mask_all, cond)
    assert torch.isfinite(gp0) and float(gp0.detach()) == 0.0
    w1s = module._feature_w1(real_p, fake_p, mask_all)
    assert len(w1s) == 4
    assert all(torch.isfinite(w).all() for w in w1s)
    assert all(float(w) == 0.0 for w in w1s)


class _ZeroHitDS(_BatchDS):
    def __init__(self, n=8, len_pts=5):
        super().__init__(n, len_pts)
        self.mask[0, :] = True
        self.points[0] = 0.0


def test_trainer_zero_hit_batch_finite():
    module = _module()
    loader = DataLoader(_ZeroHitDS(8, 5), batch_size=4)
    trainer = L.Trainer(
        max_steps=2, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(module, train_dataloaders=loader)
    d_loss = trainer.callback_metrics.get("train_d_loss")
    assert d_loss is not None and torch.isfinite(d_loss)
    metrics = trainer.validate(module, dataloaders=loader, verbose=False)
    assert "val_loss" in metrics[0]
    assert torch.isfinite(torch.tensor(metrics[0]["val_loss"]))


def test_trainer_two_steps_and_validation():
    module = _module()
    loader = DataLoader(_BatchDS(8, 5), batch_size=4)
    trainer = L.Trainer(
        # Lightning 2.6 manual optimization counts global_step per optimizer
        # step: outer step 0 updates D+G (2), outer step 1 updates D (1).
        # limit_val_batches defaults to 1.0 so trainer.validate below runs.
        max_steps=3, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(module, train_dataloaders=loader)
    d_loss = trainer.callback_metrics.get("train_d_loss")
    assert d_loss is not None and torch.isfinite(d_loss)
    assert trainer.global_step == 3 and module.step == 2
    metrics = trainer.validate(module, dataloaders=loader, verbose=False)
    assert "val_loss" in metrics[0] and torch.isfinite(torch.tensor(metrics[0]["val_loss"]))
