"""Physics observables for LEMURS truth-vs-generated evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from calogen.core.caloch_eval.HighLevelFeatures import HighLevelFeatures
from calogen.data.hlf import (
    CELLS_PER_LAYER,
    N_LAYERS,
    N_PHI,
    N_R,
    PHI_EDGES,
    PHI_MID,
    R_EDGES,
    R_MID,
    X_V,
    Y_V,
)


@dataclass
class EvalContext:
    hlf: HighLevelFeatures
    layer_boundaries: np.ndarray
    energies: np.ndarray
    showers: np.ndarray


def make_context(binning_xml: str, particle: str, showers, energies) -> EvalContext:
    hlf = HighLevelFeatures(particle, filename=binning_xml)
    hlf.CalculateFeatures(showers)
    hlf.Einc = np.asarray(energies).reshape(-1)
    boundaries = np.unique(hlf.bin_edges)
    return EvalContext(hlf=hlf, layer_boundaries=boundaries,
                       energies=hlf.Einc, showers=showers)


def e_tot_frac(ctx: EvalContext) -> np.ndarray:
    return ctx.hlf.GetEtot() / np.maximum(ctx.energies, 1.0)


def layer_energy_frac(ctx: EvalContext) -> np.ndarray:
    layers = [ctx.hlf.GetElayers()[l] for l in sorted(ctx.hlf.GetElayers())]
    return np.stack(layers, axis=1) / np.maximum(ctx.energies[:, None], 1.0)


def active_fraction(showers: np.ndarray, n_layers: int = N_LAYERS,
                    cells_per_layer: int = CELLS_PER_LAYER) -> np.ndarray:
    data = showers.reshape(showers.shape[0], n_layers, cells_per_layer)
    return (data > 0).mean(axis=2)


def native_center_of_energy(showers):
    data = showers.reshape(showers.shape[0], N_LAYERS, CELLS_PER_LAYER)
    esum = data.sum(axis=2) + 1e-16
    x = (data * X_V).sum(axis=2) / esum
    y = (data * Y_V).sum(axis=2) / esum
    wx = np.sqrt(((X_V ** 2 * data).sum(axis=2) / esum - x ** 2).clip(min=0.0))
    wy = np.sqrt(((Y_V ** 2 * data).sum(axis=2) / esum - y ** 2).clip(min=0.0))
    return x, y, wx, wy


def layer_energy_corr(showers: np.ndarray, n_layers: int = N_LAYERS,
                      cells_per_layer: int = CELLS_PER_LAYER) -> np.ndarray:
    data = showers.reshape(showers.shape[0], n_layers, cells_per_layer)
    layer_frac = data.sum(axis=2)
    return np.corrcoef(layer_frac, rowvar=False)


def event_energy_frac(showers: np.ndarray, energies, n_layers: int = N_LAYERS,
                      cells_per_layer: int = CELLS_PER_LAYER) -> np.ndarray:
    """Per-event total deposited fraction E_tot/E_inc (outlier diagnostic)."""
    data = showers.reshape(showers.shape[0], n_layers, cells_per_layer)
    etot = data.sum(axis=(1, 2))
    einc = np.asarray(energies, dtype=np.float64).reshape(-1)
    return etot / np.maximum(einc, 1.0)


def layer_energy_frac_corr(showers: np.ndarray, energies,
                           n_layers: int = N_LAYERS,
                           cells_per_layer: int = CELLS_PER_LAYER) -> np.ndarray:
    """LxL Pearson correlation of per-event layer fractions E_l/E_inc."""
    data = showers.reshape(showers.shape[0], n_layers, cells_per_layer)
    einc = np.asarray(energies, dtype=np.float64).reshape(-1)
    layer_e = data.sum(axis=2) / np.maximum(einc[:, None], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(layer_e, rowvar=False)
    # fully dead layers have zero variance -> undefined correlation
    return np.nan_to_num(corr, nan=0.0)


@dataclass
class Observable:
    name: str
    per_layer: bool
    xlabel: str
    xscale: str
    unit: str
    compute: Callable[[EvalContext], np.ndarray]


def _cog_x(ctx):
    return native_center_of_energy(ctx.showers)[0]


def _cog_y(ctx):
    return native_center_of_energy(ctx.showers)[1]


def _w_x(ctx):
    return native_center_of_energy(ctx.showers)[2]


def _w_y(ctx):
    return native_center_of_energy(ctx.showers)[3]


def _cell_energy(ctx):
    return ctx.showers[ctx.showers > 0].reshape(-1)


OBSERVABLES = {
    "incident_energy": Observable("incident_energy", False, r"$E_{inc}$ [GeV]", "linear", "GeV",
                                  lambda ctx: ctx.energies / 1e3),
    "e_tot_frac": Observable("e_tot_frac", False, r"$E_{tot}/E_{inc}$", "linear", "", e_tot_frac),
    "layer_energy_frac": Observable("layer_energy_frac", True, r"$E_l/E_{inc}$", "linear", "", layer_energy_frac),
    "active_fraction": Observable("active_fraction", True, "active cell fraction", "linear", "",
                                  lambda ctx: active_fraction(ctx.showers)),
    "cell_energy": Observable("cell_energy", False, "cell energy [MeV]", "log", "MeV", _cell_energy),
    "center_of_energy_x": Observable("center_of_energy_x", True, r"$\langle x \rangle$ [mm]", "linear", "mm", _cog_x),
    "center_of_energy_y": Observable("center_of_energy_y", True, r"$\langle y \rangle$ [mm]", "linear", "mm", _cog_y),
    "width_x": Observable("width_x", True, r"$\sigma_x$ [mm]", "linear", "mm", _w_x),
    "width_y": Observable("width_y", True, r"$\sigma_y$ [mm]", "linear", "mm", _w_y),
    "layer_energy_corr": Observable("layer_energy_corr", False, "layer", "linear", "",
                                    lambda ctx: layer_energy_frac_corr(ctx.showers, ctx.energies)),
}
