
from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from lightning.pytorch.utilities.rank_zero import rank_zero_info

from calogen.models.caloinn.features.convert import showers_to_classifier_input_torch

from ...data.datasets.mdma import MDMAStats
from ...models.mdma.lightning import CaloMDMAModule
from ...sampler.mdma import MDMASampler
from ..base import GeneratorMixin, NoiseContrastiveDensityRatioEstimator


class MDMALemursPhysicalShowerNCE(NoiseContrastiveDensityRatioEstimator):

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        batch_norm: bool = False,
        layer_norm: bool = True,
        output_dim: int = 1,
        dropout: float = 0.0,
        activation: str = "relu",
        generator_ckpt_path: str | None = None,
        log_transform: bool = False,
        generator_batch_size: int = 1000,
        threshold_mev: float | None = None,
        noise_amplifier: int = 1,
        lr: float = 1e-3,
        step_size: int = 10,
        gamma: float = 0.95,
        amsgrad: bool = True,
        stat_path: str | None = None,
        xml_path: str = "",
        xml_ptype: str  = "photon",
        kw_overrides: Optional[dict] = {}
    ):

        if generator_ckpt_path is None:
            raise ValueError("generator_ckpt_path must be provided.")
        if stat_path is None:
            raise ValueError("stat_path must be provided.")
        if threshold_mev is None:
            raise ValueError("threshold_mev must be provided.")

        stat = MDMAStats.load(stat_path)
        rank_zero_info(f"🔄 Loading sampler from {generator_ckpt_path}")

        self.sampler = MDMASampler.from_checkpoint(
            generator_ckpt_path, 
            stat, 
            device="cuda" if torch.cuda.is_available() else "cpu",
            threshold_mev=threshold_mev,
            batch_size=generator_batch_size
        )

        rank_zero_info(f"   ✅ Generator loaded. Model has {sum(p.numel() for p in self.sampler.model.parameters())} parameters.")

        super().__init__(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            batch_norm=batch_norm,
            layer_norm=layer_norm,
            output_dim=output_dim,
            dropout=dropout,
            activation=activation,
            lr=lr,
            step_size=step_size,
            gamma=gamma,
            amsgrad=amsgrad,
            noise_amplifier=noise_amplifier,
        )

        self.convert_func = partial(
            showers_to_classifier_input_torch,
            xml_path=xml_path,
            particle=xml_ptype,
            log_transform=log_transform,
            voxel_energy_cutoff=threshold_mev
        )

        self.save_hyperparameters(ignore=["sampler", "stat", "net", "convert_func", "metrics", "_val_y_hat", "_val_y", "_test_y_hat", "_test_y", "_val_z"])

    def get_input_from_batch(self, batch, return_samples: bool = False):

        # Assume unprocessed showers and conditions
        # both showers and system in MeV

        x_truth = batch["x"]
        c = batch["c"]
        e_mev = batch["e"]

        amp = self.noise_amplifier
        self.sampler.model.to(x_truth.device)
        self.sampler.device = x_truth.device

        x_gen = [
            self.sampler.sample(
                e_mev.reshape(-1),
                c[:, 0],
                c[:, 1],
            )['showers'].to(x_truth.device)
            for _ in range(amp)
        ]
        x_gen = torch.cat(x_gen, dim=0)
        # x_gen = self.sampler.sample(
        #     e_mev.reshape(-1).repeat(amp),
        #     c[:, 0].repeat(amp),
        #     c[:, 1].repeat(amp),
        # )['showers'].to(x_truth.device)

        # need to reshape to (N, C, H, W) for the convert_func
        x_gen = x_gen.permute(0, 3, 1, 2).reshape(x_gen.shape[0], -1)
        X = torch.cat([x_truth, x_gen], dim=0)
        X = self.convert_func(X, e_mev.repeat(amp+1, 1))
        
        y_truth = torch.ones(x_truth.shape[0], 1, device=x_truth.device)
        y_gen = torch.zeros(x_gen.shape[0], 1, device=x_gen.device)
        y = torch.cat([y_truth, y_gen], dim=0)

        c = c.repeat(amp+1, 1)
        X_input = torch.cat([X, c], dim=1)

        if return_samples:
            return X_input, y, None, {"samples": X, "c": e_mev.repeat(amp+1, 1), "space": "physical_mev"}
        return X_input, y, None
