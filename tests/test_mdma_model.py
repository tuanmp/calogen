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
    attn.eval()  # freeze spectral-norm power-iteration buffers
    q = torch.randn(2, 1, 16)  # mean-field query length 1
    k = torch.randn(2, 5, 16)
    mask = torch.tensor([[False] * 3 + [True] * 2, [False] * 5 + [True] * 0])
    out, _ = attn(q, k, k, key_padding_mask=mask)
    assert out.shape == (2, 1, 16) and torch.isfinite(out).all()
    k2 = k.clone(); k2[mask] = 1e3
    out2, _ = attn(q, k2, k2, key_padding_mask=mask)
    torch.testing.assert_close(out, out2, atol=1e-5, rtol=1e-5)
