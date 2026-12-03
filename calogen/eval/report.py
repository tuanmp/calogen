"""Orchestrate a LEMURS evaluation run and write artifacts."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import List

import numpy as np

from calogen.data.data_util import truth_formats
from calogen.eval.config import EvalConfig
from calogen.eval.io import load_showers
from calogen.eval.metrics import MetricRecord, distribution_metrics
from calogen.eval.observables import (
    N_LAYERS,
    OBSERVABLES,
    event_energy_frac,
    layer_energy_frac_corr,
    make_context,
)


@dataclass
class EvalResult:
    out_dir: str
    metrics: List[dict]
    artifacts: List[str]
    summary: str


def _bins_for(obs, ref_vals, gen_vals, n_bins=60, robust=False,
              qlo=0.001, qhi=0.999):
    flat = np.concatenate([np.asarray(ref_vals).reshape(-1),
                           *[np.asarray(g).reshape(-1) for g in gen_vals]])
    flat = flat[np.isfinite(flat)]
    if obs.xscale == "log":
        pos = flat[flat > 0]
        if pos.size == 0:
            return np.logspace(-6, 0, n_bins)
        if robust:
            lo, hi = np.log10(np.percentile(pos, [qlo * 100, qhi * 100]))
        else:
            lo, hi = np.log10(pos.min()), np.log10(pos.max())
        if hi <= lo:
            hi = lo + 1.0
        return np.logspace(lo, hi, n_bins)
    if robust:
        lo, hi = np.percentile(flat, [qlo * 100, qhi * 100])
    else:
        lo, hi = flat.min(), flat.max()
    if hi <= lo:
        pad = max(abs(lo), 1.0) * 1e-6
        lo, hi = lo - pad, hi + pad
    else:
        pad = 0.05 * (hi - lo)
        lo, hi = lo - pad, hi + pad
    return np.linspace(lo, hi, n_bins)


def evaluate_lemurs(cfg: EvalConfig) -> EvalResult:
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from calogen.eval.plots import (
        corr_diff_plot,
        corr_matrix_plot,
        hist_with_ratio,
        save_fig,
        set_style,
    )

    set_style()
    os.makedirs(cfg.out_dir, exist_ok=True)

    names = cfg.observables or list(OBSERVABLES)
    for n in names:
        if n not in OBSERVABLES:
            raise ValueError(f"Unknown observable {n!r}; valid: {sorted(OBSERVABLES)}")

    truth_format = truth_formats['lemurs']

    print("Loading showers...")
    
    truth = load_showers(cfg.truth, "GEANT4", max_events=cfg.max_events, truth_format=truth_format,
                         threshold_mev=cfg.threshold_mev,
                         energy_range=cfg.energy_range, seed=cfg.seed)
    gens = [load_showers(g["path"], g["label"], max_events=cfg.max_events, truth_format=truth_format,
                         threshold_mev=cfg.threshold_mev,
                         energy_range=cfg.energy_range, seed=cfg.seed)
            for g in cfg.generators]

    ctx_truth = make_context(cfg.binning_xml, cfg.particle, truth.showers, truth.energies)
    ctx_gens = [make_context(cfg.binning_xml, cfg.particle, g.showers, g.energies) for g in gens]

    records: List[MetricRecord] = []
    artifacts: List[str] = []
    lines = [f"Truth: {cfg.truth} ({len(truth.showers)} events)"]

    pdf = PdfPages(os.path.join(cfg.out_dir, "summary.pdf")) if cfg.make_pdf else None

    def emit(fig, path):
        save_fig(fig, path, close=False)
        if pdf is not None:
            pdf.savefig(fig)
        plt.close(fig)
        artifacts.append(path)

    for name in names:

        print(f"Processing observable {name}...")


        obs = OBSERVABLES[name]
        ref = obs.compute(ctx_truth)
        gen_vals = {g.label: obs.compute(ctx) for g, ctx in zip(gens, ctx_gens)}

        if name == "layer_energy_corr":
            def masked_corr(ctx, tag):
                frac = event_energy_frac(ctx.showers, ctx.energies)
                if cfg.outlier_frac_max is None:
                    keep = np.ones(frac.shape, dtype=bool)
                    note = "no cut"
                else:
                    keep = frac <= cfg.outlier_frac_max
                    note = f"{int((~keep).sum())} excluded (E_tot/E_inc > {cfg.outlier_frac_max})"
                print(f"{name}: {tag} {int(keep.sum())}/{len(keep)} events kept, {note}")
                corr = layer_energy_frac_corr(ctx.showers[keep], ctx.energies[keep])
                return corr, int((~keep).sum())

            ref_corr, _ = masked_corr(ctx_truth, "GEANT4")
            emit(corr_matrix_plot(ref_corr, "GEANT4"),
                 os.path.join(cfg.out_dir, "plots", "layer_energy_corr_truth.png"))

            parts = []
            for g, ctx in zip(gens, ctx_gens):
                gen_corr, n_excl = masked_corr(ctx, g.label)
                safe = str(g.label).replace(" ", "_").replace("/", "_")
                emit(corr_matrix_plot(gen_corr, g.label),
                     os.path.join(cfg.out_dir, "plots", f"layer_energy_corr_{safe}.png"))
                diff = ref_corr - gen_corr
                emit(corr_diff_plot(diff, f"GEANT4 − {g.label}", vmax=cfg.corr_diff_vmax),
                     os.path.join(cfg.out_dir, "plots", f"layer_energy_corr_diff_{safe}.png"))
                frob = float(np.linalg.norm(diff))
                records.append(MetricRecord(name, -1, "corr_frobenius", frob, g.label))
                records.append(MetricRecord(name, -1, "n_outliers", float(n_excl), g.label))
                parts.append(f"{g.label}: frobenius={frob:.4g}, excluded={n_excl}")
            lines.append(f"{name}: " + " | ".join(parts))
            continue

        bins = _bins_for(obs, ref, list(gen_vals.values()))
        bins_plot = _bins_for(obs, ref, [], robust=False)
        for g in gens:
            records += distribution_metrics(ref, gen_vals[g.label], name, bins,
                                            obs.per_layer, N_LAYERS, generator=g.label)

        if obs.per_layer:
            for layer in range(N_LAYERS):
                fig = hist_with_ratio(ref[:, layer], {k: v[:, layer] for k, v in gen_vals.items()},
                                      bins=bins_plot, xlabel=obs.xlabel, xscale=obs.xscale)
                emit(fig, os.path.join(cfg.out_dir, "plots", f"{name}_layer{layer + 1:02d}.png"))
        else:
            fig = hist_with_ratio(ref, gen_vals, bins=bins_plot, xlabel=obs.xlabel, xscale=obs.xscale)
            emit(fig, os.path.join(cfg.out_dir, "plots", f"{name}.png"))

        parts = []
        for g in gens:
            w = [r.value for r in records
                 if r.observable == name and r.metric == "wasserstein" and r.generator == g.label]
            if not w:
                parts.append(f"{g.label}: n/a")
            elif obs.per_layer:
                parts.append(f"{g.label}: mean wasserstein={np.mean(w):.4g}")
            else:
                parts.append(f"{g.label}: wasserstein={w[0]:.4g}")
        lines.append(f"{name}: " + " | ".join(parts))

    if pdf is not None:
        pdf.close()
        artifacts.append(os.path.join(cfg.out_dir, "summary.pdf"))

    metrics = [asdict(r) for r in records]
    with open(os.path.join(cfg.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    summary = "\n".join(lines)
    with open(os.path.join(cfg.out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    return EvalResult(out_dir=cfg.out_dir, metrics=metrics, artifacts=artifacts, summary=summary)
