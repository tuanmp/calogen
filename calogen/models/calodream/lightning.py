"""Lightning module for the CaloDREAM conditional-flow-matching models."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from vit4hep.models.base_model import CFM

from calogen.models.base import BaseGenerativeModule

from .model import STAGES, ShapeCFM, build_net

DEFAULT_ODEINT = {"method": "rk4", "options": {"step_size": 0.05}}


class CaloDREAMModule(BaseGenerativeModule):
    """One CFM model per run, either the energy stage or the shape stage.

    The objective follows ``vit4hep``: sample ``t ~ U(0,1)``, form the linear
    trajectory between noise and data, and regress the velocity. Optimiser
    defaults match their training config (AdamW, lr 1e-4, cosine to zero).
    """

    plugin_name = "calodream"

    def __init__(
        self,
        stage: str,
        net_params: dict,
        shape: list[int],
        patch_shape: list[int] | None = None,
        in_channels: int = 1,
        time_distribution: str = "uniform",
        trajectory: str = "linear",
        odeint_kwargs: dict | None = None,
        optimizer: str = "AdamW",
        lr: float = 1.0e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
        weight_decay: float = 1.0e-4,
        iterations: int = 2_000_000,
        scheduler: str | None = "cosine",
        cosine_eta_min: float = 0.0,
    ) -> None:
        super().__init__()
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        self.save_hyperparameters()
        # Lightning stores init args in hparams only; keep the ones we read.
        self.stage = stage

        net = build_net(stage, net_params)
        common = dict(
            shape=list(shape),
            time_distribution=time_distribution,
            trajectory=trajectory,
            odeint_kwargs=dict(odeint_kwargs or DEFAULT_ODEINT),
        )
        if stage == "shape":
            if patch_shape is None:
                raise ValueError("the shape stage requires patch_shape")
            self.cfm = ShapeCFM(
                net, patch_shape=patch_shape, in_channels=in_channels, **common
            )
        else:
            self.cfm = CFM(net, **common)

    # -- data layout ------------------------------------------------------
    def _unpack(self, batch: dict[str, torch.Tensor]):
        x = batch["x"].float()
        c = batch["c"].float()
        if self.stage == "shape":
            # (B, R, Phi, Z) -> (B, 1, Z, Phi, R), as vit4hep's LEMURSCFM does
            x = x.permute(0, 3, 2, 1).unsqueeze(1)
        return x, c

    def to_data_layout(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of the shape-stage permutation."""
        if self.stage == "shape":
            return x.squeeze(1).permute(0, 3, 2, 1)
        return x

    # -- objective --------------------------------------------------------
    def _velocity_loss(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t = self.cfm.time_distribution.sample(
            [x.shape[0]] + [1] * (x.dim() - 1)
        ).to(x)
        x_0 = torch.randn_like(x)
        x_t, v_target = self.cfm.trajectory(x_0, x, t)
        v = self.cfm.forward(x_t, t.reshape(-1, 1), c)
        return F.mse_loss(v, v_target)

    def training_step(self, batch, batch_idx):
        x, c = self._unpack(batch)
        loss = self._velocity_loss(x, c)
        
        return {"loss": loss}

    def on_train_batch_end(self, outputs: Mapping[str, Any] , batch: Any, batch_idx: int) -> None:
        c = batch["c"]
        self.log("train_loss", outputs["loss"], on_step=True, on_epoch=True,
                         prog_bar=True, batch_size=c.shape[0])
        
    def validation_step(self, batch, batch_idx):
        x, c = self._unpack(batch)
        loss = self._velocity_loss(x, c)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=x.shape[0])
        return {"loss": loss}

    def on_validation_batch_end(self, outputs: Mapping[str, Any], batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        c = batch["c"]
        self.log("val_loss", outputs["loss"], on_step=True, on_epoch=True,
                         prog_bar=True, batch_size=c.shape[0])

    # -- optimisation -----------------------------------------------------
    def configure_optimizers(self):
        if self.hparams.optimizer != "AdamW":
            raise ValueError(
                f"only AdamW is implemented (got {self.hparams.optimizer!r}); "
                "vit4hep's other options need pytorch_optimizer"
            )
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            betas=tuple(self.hparams.betas),
            eps=self.hparams.eps,
            weight_decay=self.hparams.weight_decay,
        )
        if self.hparams.scheduler is None:
            return optimizer
        if self.hparams.scheduler != "cosine":
            raise ValueError(f"unknown scheduler {self.hparams.scheduler!r}")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(self.hparams.iterations)),
            eta_min=self.hparams.cosine_eta_min,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


    # -- sampling ---------------------------------------------------------
    @torch.inference_mode()
    def sample_batch(self, condition: torch.Tensor) -> torch.Tensor:
        """Integrate the ODE; returns model-space samples."""
        return self.cfm.sample_batch(condition.float())

    def sample(self, num_pts: int, condition: torch.Tensor) -> torch.Tensor:
        """Draw ``num_pts`` samples per condition row, in model space."""
        condition = condition.float()
        if condition.shape[0] != num_pts:
            condition = condition.repeat_interleave(num_pts, dim=0)
        return self.sample_batch(condition)

    def log_prob(self, x, condition):  # pragma: no cover - CFM has no density
        raise NotImplementedError("CaloDREAM is an ODE flow; log_prob needs many solves")
