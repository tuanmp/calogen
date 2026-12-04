"""CaloDREAM networks and conditional flow matching.

Mirrors ``vit4hep@bad2e38``: a ``ParallelTransformer`` for the energy stage and
a DiT-style ``ViT`` over patches for the shape stage, both trained with the
linear-trajectory CFM objective.
"""

from __future__ import annotations

import torch
from torchdiffeq import odeint

from vit4hep.models.base_model import CFM
from vit4hep.nn.cfm.transformer_cfm import ParallelTransformer
from vit4hep.nn.vit import ViT

STAGES = ("energy", "shape")


def build_net(stage: str, net_params: dict):
    """Instantiate the stage's velocity network from a plain parameter dict."""
    if stage == "energy":
        return ParallelTransformer(net_params)
    if stage == "shape":
        return ViT(net_params)
    raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")


class ShapeCFM(CFM):
    """CFM over a 3-D grid, operating on flattened patches.

    Everything here is in *model space* ``(B, C, *shape)``; the caller converts
    from the datamodule layout ``(B, 9, 16, 45)``.
    """

    def __init__(self, net, patch_shape, in_channels: int = 1, **kwargs) -> None:
        super().__init__(net, **kwargs)
        self.patch_shape = tuple(int(p) for p in patch_shape)
        self.in_channels = int(in_channels)
        if len(self.patch_shape) != 3 or len(self.shape) != 3:
            raise ValueError(
                f"ShapeCFM needs a 3-D grid and patch shape, got {self.shape} / "
                f"{self.patch_shape}"
            )
        self.num_patches = tuple(s // p for s, p in zip(self.shape, self.patch_shape))
        for size, patch in zip(self.shape, self.patch_shape):
            if size % patch:
                raise ValueError(
                    f"grid size {size} is not divisible by patch size {patch}"
                )

    # -- patchify: "b c (l p1) (a p2) (r p3) <-> b (l a r) (p1 p2 p3 c)" ----
    def to_patches(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        l, a, r = self.num_patches
        p1, p2, p3 = self.patch_shape
        y = x.reshape(b, c, l, p1, a, p2, r, p3)
        y = y.permute(0, 2, 4, 6, 3, 5, 7, 1)
        return y.reshape(b, l * a * r, p1 * p2 * p3 * c)

    def from_patches(self, z: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        l, a, r = self.num_patches
        p1, p2, p3 = self.patch_shape
        c = self.in_channels
        y = z.reshape(b, l, a, r, p1, p2, p3, c)
        # (b, l, a, r, p1, p2, p3, c) -> (b, c, l, p1, a, p2, r, p3)
        y = y.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return y.reshape(b, c, l * p1, a * p2, r * p3)

    def forward(self, x, t, c):  # noqa: D102 - matches CFM
        return self.from_patches(self.net(self.to_patches(x), t, c))

    @torch.inference_mode()
    def sample_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """Integrate the ODE from pure noise, conditioned on ``batch``."""
        dtype, device = batch.dtype, batch.device
        x_t0 = torch.randn(
            (batch.shape[0], self.in_channels, *self.shape), dtype=dtype, device=device
        )

        def velocity(t, x_t):
            t_batch = t.repeat((x_t.shape[0], 1)).to(device)
            return self.forward(x_t, t_batch, batch)

        return odeint(
            velocity,
            x_t0,
            torch.tensor([0.0, 1.0], dtype=dtype, device=device),
            **self.odeint_kwargs,
        )[-1]
