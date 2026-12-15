"""Two-stage CaloDREAM sampling: energy net -> u -> shape net -> MeV showers."""

from __future__ import annotations

import torch

from calogen.data.datasets.calodream import CaloDREAMPreprocess, CaloDREAMStats
from calogen.models.calodream import CaloDREAMModule


class CaloDREAMSampler:
    """Compose the energy and shape stages into physical LEMURS showers.

    Conditions are the **encoded** ``(B, 3)`` triple straight from the dataloader
    (``batch["c"]``); the raw incident energy is only needed for the inverse
    chain and the output, and comes from ``batch[truth_format.energy_key]``.
    """

    def __init__(
        self,
        energy_module,
        shape_module,
        stats: CaloDREAMStats,
        label_vector=(0.0, 0.0, 0.0, 0.0, 1.0),
        device: str = "cuda",
        batch_size: int = 1000,
    ) -> None:
        if getattr(energy_module, "stage", None) != "energy":
            raise ValueError("energy_module must have stage='energy'")
        if getattr(shape_module, "stage", None) != "shape":
            raise ValueError("shape_module must have stage='shape'")

        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.energy_module = energy_module.to(self.device).eval()
        self.shape_module = shape_module.to(self.device).eval()

        # One preprocess object holds both encodings: u_to_shape_space uses the
        # per-element energy stats, inverse_x uses the shape stats.
        self.pre = CaloDREAMPreprocess("shape", stats)
        self.label = torch.as_tensor(
            label_vector, dtype=torch.float32, device=self.device
        )

    @classmethod
    def from_checkpoints(
        cls,
        energy_ckpt: str,
        shape_ckpt: str,
        stats: CaloDREAMStats,
        label_vector=(0.0, 0.0, 0.0, 0.0, 1.0),
        device: str = "cuda",
        batch_size: int = 1000,
    ) -> "CaloDREAMSampler":
        energy = CaloDREAMModule.load_from_checkpoint(energy_ckpt, map_location=device)
        shape = CaloDREAMModule.load_from_checkpoint(shape_ckpt, map_location=device)
        return cls(energy, shape, stats, label_vector=label_vector,
                   device=device, batch_size=batch_size)

    @torch.inference_mode()
    def sample(self, conditions: torch.Tensor, energy: torch.Tensor) -> dict:
        """Draw showers for a batch of conditions.

        Args:
            conditions: encoded ``(B, 3)`` = ``[E, θ, φ]`` min-max scaled.
            energy: incident energy in MeV, ``(B, 1)`` or ``(B,)``.

        Returns:
            ``{"showers": (B, 9, 16, 45) float32 MeV, "u0_outside": int}``.
        """
        conditions = conditions.float().to(self.device)
        energy = energy.float().to(self.device).reshape(-1, 1)
        if conditions.ndim != 2 or conditions.shape[1] != 3:
            raise ValueError(
                f"conditions must be (B, 3), got {tuple(conditions.shape)}"
            )

        u_energy = self.energy_module.sample_batch(conditions)
        u_shape = self.pre.u_to_shape_space(u_energy)

        n = conditions.shape[0]
        cond53 = torch.cat(
            [u_shape, conditions, self.label.expand(n, -1)], dim=1
        )
        x = self.shape_module.sample_batch(cond53)
        x = self.shape_module.to_data_layout(x)
        showers = self.pre.inverse_x(x, u_shape, energy)

        return {
            "showers": showers.detach().float().cpu(),
            "u0_outside": self.pre.u0_outside(u_shape),
        }
