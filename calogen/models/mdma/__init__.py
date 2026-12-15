"""MDMA mean-field WGAN model package."""

from calogen.models.mdma.lightning import CaloMDMAModule
from calogen.models.mdma.model import (
    Block,
    CloudNorm,
    CosineWarmupScheduler,
    Disc,
    Gen,
    MultiheadL2Attention,
)

__all__ = [
    "Gen",
    "Disc",
    "MultiheadL2Attention",
    "CloudNorm",
    "Block",
    "CosineWarmupScheduler",
    "CaloMDMAModule",
]
