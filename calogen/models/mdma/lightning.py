"""Lightning module for MDMA WGAN-GP training and sampling."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from calogen.models.base import BaseGenerativeModule
from calogen.models.mdma.model import CosineWarmupScheduler, Disc, Gen


class CaloMDMAModule(BaseGenerativeModule):
    """MDMA mean-field WGAN-GP Lightning module."""

    plugin_name = "mdma"

    def __init__(
        self,
        gen_params: dict,
        disc_params: dict,
        avg_hit_count: float = 2715.0,
        lr: float = 1e-4,
        betas=(0.0, 0.999),
        eps: float = 1e-14,
        weight_decay: float = 0.0,
        gen_every: int = 3,
        lambda_gp: float = 100.0,
        mean_field_loss: bool = True,
        mean_field_steps: int = 50_000,
        warmup_steps: int = 2000,
        max_iters: int = 3_000_000,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self.gen_net = Gen(**gen_params)
        self.dis_net = Disc(**disc_params)
        self.n_dim = int(gen_params.get("n_dim", 4))
        self.step = 0
        self.set_avg_hit_count(avg_hit_count)

    def set_avg_hit_count(self, value):
        self.avg_hit_count = float(value)
        self.gen_net.avg_n = self.avg_hit_count
        self.dis_net.avg_n = self.avg_hit_count

    def on_fit_start(self):
        datamodule = getattr(self.trainer, "datamodule", None)
        stats = getattr(datamodule, "stats", None) if datamodule is not None else None
        if stats is not None:
            if isinstance(stats, dict):
                avg = stats.get("avg_hit_count")
            else:
                avg = getattr(stats, "avg_hit_count", None)
            if avg is not None:
                self.set_avg_hit_count(avg)
                self.hparams.avg_hit_count = self.avg_hit_count

    def _unpack(self, batch):
        points = batch["points"].float()
        mask = batch["mask"].bool()
        points = points * (~mask).unsqueeze(-1)
        cond = batch["cond"].float().unsqueeze(1)
        return points, mask, cond

    def _generate(self, points, mask, cond):
        z = torch.randn_like(points)
        z[mask] = 0
        return self.gen_net(z, mask, cond)

    def _gradient_penalty(self, real, fake, mask, cond):
        valid = ~mask
        alpha = torch.rand(
            real.shape[0], 1, 1, device=real.device, dtype=real.dtype
        )
        interp = (alpha * real + (1 - alpha) * fake) * valid.unsqueeze(-1)
        interp.requires_grad_(True)
        score, _ = self.dis_net(interp, mask, cond)
        grads = torch.autograd.grad(
            score.sum(), interp, create_graph=True
        )[0]
        gnorm = (
            ((grads ** 2).sum(-1) * valid.float())
            .sum(1)
            .clamp_min(1e-24)
            .sqrt()
        )
        penalty = (gnorm - 1) ** 2
        has_valid = valid.any(dim=1)
        return (penalty * has_valid.float()).sum() / has_valid.float().sum().clamp_min(1.0)

    def training_step(self, batch, batch_idx):
        opt_d, opt_g = self.optimizers()
        sched_d, sched_g = self.lr_schedulers()
        points, mask, cond = self._unpack(batch)
        batch_size = points.shape[0]

        with torch.no_grad():
            fake = self._generate(points, mask, cond)
        pred_real, mean_field_real = self.dis_net(points, mask, cond)
        pred_fake, _ = self.dis_net(fake, mask, cond)
        d_loss = (-pred_real + pred_fake).mean() + (
            self.hparams.lambda_gp * self._gradient_penalty(points, fake, mask, cond)
        )
        opt_d.zero_grad()
        self.manual_backward(d_loss)
        opt_d.step()

        if self.step % self.hparams.gen_every == 0:
            fake_g = self._generate(points, mask, cond)
            pred_g, mf_g = self.dis_net(fake_g, mask, cond)
            g_loss = (-pred_g).mean()
            if (
                self.hparams.mean_field_loss
                and self.step < self.hparams.mean_field_steps
            ):
                g_loss = g_loss + F.mse_loss(mf_g, mean_field_real.detach())
            opt_g.zero_grad()
            self.manual_backward(g_loss)
            opt_g.step()
            self.log(
                "train_g_loss",
                g_loss.detach(),
                batch_size=batch_size,
                on_step=True,
                on_epoch=True,
            )

        sched_d.step()
        sched_g.step()

        self.log(
            "train_d_loss",
            d_loss.detach(),
            batch_size=batch_size,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.step += 1

    def configure_optimizers(self):
        opt_g = torch.optim.Adam(
            self.gen_net.parameters(),
            lr=self.hparams.lr,
            betas=tuple(self.hparams.betas),
            eps=self.hparams.eps,
        )
        opt_d = torch.optim.AdamW(
            self.dis_net.parameters(),
            lr=self.hparams.lr,
            betas=tuple(self.hparams.betas),
            eps=self.hparams.eps,
            weight_decay=self.hparams.weight_decay,
        )
        sched_d = CosineWarmupScheduler(
            opt_d, self.hparams.warmup_steps, self.hparams.max_iters
        )
        sched_g = CosineWarmupScheduler(
            opt_g, self.hparams.warmup_steps, self.hparams.max_iters
        )
        return [opt_d, opt_g], [sched_d, sched_g]

    def _feature_w1(self, real, fake, mask):
        valid = ~mask
        w1s = []
        for d in range(real.shape[-1]):
            a = real[..., d][valid]
            b = fake[..., d][valid]
            if a.numel() == 0:
                w1s.append(real.new_zeros(()))
            else:
                w1s.append((torch.sort(a).values - torch.sort(b).values).abs().mean())
        return w1s

    def validation_step(self, batch, batch_idx):
        points, mask, cond = self._unpack(batch)
        with torch.no_grad():
            fake = self._generate(points, mask, cond)
            w1s = self._feature_w1(points, fake, mask)
            val_loss = torch.stack(w1s).mean()
        self.log(
            "val_loss",
            val_loss,
            on_epoch=True,
            prog_bar=True,
            batch_size=points.shape[0],
        )
        for i, w1 in enumerate(w1s):
            self.log(
                f"val_w1_feature_{i}",
                w1,
                on_epoch=True,
                batch_size=points.shape[0],
            )
        return {"loss": val_loss.detach()}

    @torch.inference_mode()
    def sample_points(self, mask, cond):
        mask = mask.bool()
        cond = cond.float()
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        device = next(self.gen_net.parameters()).device
        mask = mask.to(device)
        z = torch.randn(
            mask.shape[0],
            mask.shape[1],
            self.n_dim,
            device=device,
            dtype=torch.float32,
        )
        z[mask] = 0
        return self.gen_net(
            z.to(device),
            mask,
            cond.to(device),
        )

    def log_prob(self, x, condition):
        raise NotImplementedError(
            "MDMA is a GAN; log_prob needs an external density estimator"
        )
