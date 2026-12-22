"""MDMA point-cloud sampler: empirical hit-count sampling and truth-grid decode."""

from __future__ import annotations

import numpy as np
import torch

from calogen.data.datasets.mdma import (
    THRESHOLD_MEV,
    MDMAPreprocess,
    MDMAStats,
)
from calogen.models.mdma import CaloMDMAModule


class MDMASampler:
    """Sample LEMURS showers from an MDMA point-cloud generator."""

    def __init__(
        self,
        model,
        stats: MDMAStats,
        threshold_mev: float = THRESHOLD_MEV,
        device: str = "cuda",
        batch_size: int = 1000,
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.stats = stats
        self.threshold_mev = float(threshold_mev)
        self.model = model.to(self.device).eval()
        self.pre = MDMAPreprocess(
            stats, threshold_mev=threshold_mev, jitter=False
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        stats: MDMAStats,
        threshold_mev: float = THRESHOLD_MEV,
        device: str = "cuda",
        batch_size: int = 1000,
    ) -> "MDMASampler":
        model = CaloMDMAModule.load_from_checkpoint(
            ckpt_path, map_location=device
        )
        return cls(
            model,
            stats,
            threshold_mev=threshold_mev,
            device=device,
            batch_size=batch_size,
        )

    @torch.inference_mode()
    def sample(self, e: torch.Tensor | np.ndarray, th: torch.Tensor | np.ndarray, ph: torch.Tensor | np.ndarray, rng=None) -> dict[str, torch.Tensor]:

        if not isinstance(e, torch.Tensor):
            e = torch.as_tensor(e, dtype=torch.float32)
        if not isinstance(th, torch.Tensor):
            th = torch.as_tensor(th, dtype=torch.float32)
        if not isinstance(ph, torch.Tensor):
            ph = torch.as_tensor(ph, dtype=torch.float32)

        e = e.reshape(-1).cpu()
        th = th.reshape(-1).cpu()
        ph = ph.reshape(-1).cpu()

        if not (e.numel() == th.numel() == ph.numel()) or e.numel() == 0:
            raise ValueError(
                "energy, theta and phi must have the same length and be non-empty"
            )

        n_np = self.stats.sample_hit_count(e, rng=rng)
        if int(n_np.min()) < 1:
            raise ValueError("sampled hit counts must be >= 1")

        base = self.pre.encode_conditions(e, th, ph)
        cond = torch.cat(
            [
                base,
                torch.from_numpy(n_np.astype(np.float32)).unsqueeze(1)
                / float(self.stats.avg_hit_count),
            ],
            dim=1,
        ).to(self.device)

        n_dev = torch.from_numpy(n_np.astype(np.int64)).to(self.device)
        max_n = int(n_np.max())
        mask = (
            torch.arange(max_n, device=self.device).unsqueeze(0)
            >= n_dev.unsqueeze(1)
        )

        points = self.model.sample_points(mask, cond)
        # Treat exact all-zero point rows (degenerate/dummy model outputs) as
        # absent: decoding encoded energy 0 is not 0 MeV, so an unguarded zero
        # row would scatter a spurious hit into cell (0, 0, 0).
        absent = (points == 0).all(dim=-1)
        showers = self.pre.points_to_showers(points, mask | absent)
        showers = showers.detach().float().cpu()

        occupied = (showers > 0).sum(dim=(1, 2, 3)).to(torch.int32)
        return {
            "showers": showers,
            "hit_count": torch.from_numpy(n_np.astype(np.int32)),
            "occupied_cells": occupied,
        }
