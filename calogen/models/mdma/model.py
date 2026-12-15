"""MDMA mean-field generator and critic networks.

Ported from the calibrated MDMA CaloChallenge configuration
(arXiv:2408.04997, ``kaechb/MDMA``). Generator blocks use standard
dot-product attention; critic blocks use :class:`MultiheadL2Attention` when
``L2=True``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as _spectral_norm


def _apply_spectral_norm(linear):
    """Spectral-norm parametrization with converged initial singular vectors.

    The parametrization runs one power iteration per training forward; running
    extra iterations at construction makes repeated forward passes on fixed
    weights numerically deterministic (no measurable padding leakage).
    """
    linear = _spectral_norm(linear)
    for name, plist in linear.parametrizations.items():
        for sn in plist:
            if hasattr(sn, "_power_method") and hasattr(plist, "original"):
                mat = sn._reshape_weight_to_matrix(plist.original)
                sn._power_method(mat, 256)
    return linear


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by cosine decay with inverse-step tail."""

    def __init__(self, optimizer, warmup, max_iters):
        self.warmup = warmup
        self.max_num_iters = max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + math.cos(math.pi * epoch / self.max_num_iters))
        if epoch >= self.max_num_iters:
            lr_factor *= self.max_num_iters / epoch
        if epoch <= self.warmup:
            lr_factor *= epoch * 1.0 / self.warmup
        return lr_factor


class MultiheadL2Attention(nn.Module):
    """Multi-head attention with negative L2 distance scores."""

    def __init__(self, embed_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        assert (
            self.head_dim * num_heads == embed_size
        ), "Embedding size should be divisible by number of heads"

        self.q_linear = _apply_spectral_norm(nn.Linear(embed_size, embed_size, bias=False))
        self.k_linear = _apply_spectral_norm(nn.Linear(embed_size, embed_size, bias=False))
        self.v_linear = _apply_spectral_norm(nn.Linear(embed_size, embed_size, bias=False))
        self.out = _apply_spectral_norm(nn.Linear(embed_size, embed_size, bias=False))

    def forward(self, Q, K, V, key_padding_mask=None, need_weights=False):
        batch_size, lq, _ = Q.shape
        lk = K.shape[1]

        Q = self.q_linear(Q)
        K = self.k_linear(K)
        V = self.v_linear(V)

        Q = Q.reshape(batch_size, lq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.reshape(batch_size, lk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.reshape(batch_size, lk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        l2_distances = -torch.norm(Q.unsqueeze(3) - K.unsqueeze(2), dim=-1)
        if key_padding_mask is not None:
            pad = key_padding_mask.to(torch.bool)[:, None, None, :]
            l2_distances = l2_distances.masked_fill(pad, float("-inf"))
        scores = F.softmax(l2_distances, dim=-1)
        # All-masked queries (zero valid hits) produce NaNs; callers reject them.
        scores = torch.nan_to_num(scores, nan=0.0)

        out = torch.matmul(scores, V)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, lq, self.num_heads * self.head_dim)
        return self.out(out), None


class CloudNorm(nn.Module):
    """Per-feature normalization over valid points of each cloud."""

    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, point_cloud, mask=None):
        if mask is None:
            valid = torch.ones(
                point_cloud.shape[:2], dtype=torch.bool, device=point_cloud.device
            )
        else:
            valid = ~mask.to(torch.bool)
        valid_f = valid.unsqueeze(-1).float()
        denom = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        mean = (point_cloud * valid_f).sum(dim=1, keepdim=True) / denom
        var = (((point_cloud - mean) ** 2) * valid_f).sum(dim=1, keepdim=True) / denom
        std = torch.sqrt(var)
        out = (point_cloud - mean) / (std + self.eps)
        return out * valid_f


class Block(nn.Module):
    """One MDMA residual block with a mean-field query token."""

    def __init__(self, embed_dim, num_heads, hidden, dropout, cond_dim, glu,
                 cloudnorm, critic, L2=False):
        super().__init__()
        lin = (lambda *a, **kw: _apply_spectral_norm(nn.Linear(*a, **kw))) if critic else nn.Linear
        self.fc0 = lin(embed_dim, hidden)
        self.fc1 = lin(hidden * 2, embed_dim)
        self.fc1_cls = lin(hidden + 1, hidden)
        self.fc2_cls = lin(hidden, embed_dim)
        self.cond_cls = lin(cond_dim - 1, hidden)
        self.glu = glu
        self.cloudnorm = CloudNorm() if cloudnorm else None
        if critic and L2:
            self.attn = MultiheadL2Attention(hidden, num_heads)
        else:
            self.attn = nn.MultiheadAttention(
                hidden, num_heads, batch_first=True, dropout=dropout
            )
        self.act = nn.LeakyReLU()
        self.ln = nn.LayerNorm(hidden)

    def forward(self, x, x_cls, cond, mask):
        res = x
        x = self.fc0(self.act(x))
        if self.cloudnorm is not None:
            x = self.cloudnorm(x, mask)
        x_cls = self.ln(self.fc0(self.act(x_cls)))
        x_cls, _ = self.attn(x_cls, x, x, key_padding_mask=mask, need_weights=False)
        x_cls = self.fc1_cls(torch.cat((x_cls, cond[..., -1:]), dim=-1))
        if self.glu:
            x_cls = self.act(
                F.glu(torch.cat((x_cls, self.cond_cls(cond[..., :-1])), dim=-1))
            )
        x = self.fc1(
            torch.cat((x, x_cls.expand(-1, x.shape[1], -1)), dim=-1)
        ) + res
        x_cls = self.act(self.fc2_cls(x_cls))
        return x, x_cls, None


class Gen(nn.Module):
    """MDMA mean-field generator."""

    def __init__(self, n_dim=4, l_dim_gen=16, hidden_gen=128, num_layers_gen=4,
                 heads_gen=16, cond_dim=4, cloudnormgen=False, glu=True, L2=True):
        super().__init__()
        if cond_dim < 2:
            raise ValueError("Gen requires cond_dim >= 2")
        self.avg_n = 1.0
        self.embbed = nn.Linear(n_dim, l_dim_gen)
        self.encoder = nn.ModuleList([
            Block(
                embed_dim=l_dim_gen, num_heads=heads_gen, hidden=hidden_gen,
                dropout=0.0, cond_dim=cond_dim, glu=glu,
                cloudnorm=cloudnormgen, critic=False, L2=L2,
            )
            for _ in range(num_layers_gen)
        ])
        self.out = nn.Linear(l_dim_gen, n_dim)
        self.act = nn.LeakyReLU()
        self.cond = nn.Linear(cond_dim - 1, l_dim_gen)

    def forward(self, x, mask, cond):
        valid = (~mask.to(torch.bool)).unsqueeze(-1)
        x = self.act(self.embbed(x)) * valid
        cond_proj = self.cond(cond[..., :-1]).expand(-1, x.shape[1], -1)
        x = F.glu(torch.cat((x, cond_proj), dim=-1)) * valid
        x_cls = x.sum(1, keepdim=True) / self.avg_n
        for layer in self.encoder:
            x, x_cls, _ = layer(x, x_cls, cond, mask)
            x = x * valid
        return self.out(self.act(x)) * valid


class Disc(nn.Module):
    """MDMA mean-field critic."""

    def __init__(self, n_dim=4, l_dim=16, hidden=128, num_layers=3, heads=8,
                 dropout=0.0, cond_dim=4, cloudnorm=False, glu=True, L2=True):
        super().__init__()
        self.avg_n = 1.0
        self.embbed = _apply_spectral_norm(nn.Linear(n_dim, l_dim))
        self.encoder = nn.ModuleList([
            Block(
                embed_dim=l_dim, num_heads=heads, hidden=hidden, dropout=dropout,
                cond_dim=cond_dim, glu=glu, cloudnorm=cloudnorm, critic=True, L2=L2,
            )
            for _ in range(num_layers)
        ])
        self.out = _apply_spectral_norm(nn.Linear(l_dim, 1))
        self.embbed_cls = _apply_spectral_norm(nn.Linear(l_dim + cond_dim, l_dim))
        self.fc1 = nn.Linear(l_dim + cond_dim, hidden)
        self.fc2 = nn.Linear(hidden, l_dim)
        self.act = nn.LeakyReLU()

    def forward(self, x, mask, cond):
        valid = (~mask.to(torch.bool)).unsqueeze(-1)
        x = self.act(self.embbed(x)) * valid
        x_cls = torch.cat(
            ((x.sum(1) / self.avg_n).unsqueeze(1), cond), dim=-1
        )
        x_cls = self.act(self.embbed_cls(x_cls))
        for layer in self.encoder:
            x, x_cls, _ = layer(x, x_cls, cond, mask)
            x = x * valid
        h = self.act(self.fc1(self.act(torch.cat((x_cls, cond), dim=-1))))
        mean_field = h
        x_cls = self.act(self.fc2(h))
        return self.out(x_cls), mean_field
