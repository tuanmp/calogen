import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import matplotlib
matplotlib.use("Agg")
import numpy as np

from calogen.eval.plots import (
    corr_diff_plot,
    corr_matrix_plot,
    hist_with_ratio,
    save_fig,
    set_style,
)


def test_hist_with_ratio_and_save(tmp_path):
    set_style()
    rng = np.random.RandomState(0)
    ref = rng.normal(size=1000)
    gens = {"CaloINN": rng.normal(loc=0.1, size=1000)}
    fig = hist_with_ratio(ref, gens, bins=np.linspace(-4, 4, 25), xlabel="x")
    assert len(fig.axes) == 2  # main + ratio
    out = tmp_path / "x.png"
    save_fig(fig, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_corr_matrix_plot_and_save(tmp_path):
    set_style()
    rng = np.random.RandomState(0)
    x = rng.normal(size=500)
    m = np.corrcoef(np.stack([x, 0.9 * x + rng.normal(scale=0.1, size=500)]))
    fig = corr_matrix_plot(m, "GEANT4")
    assert len(fig.axes) == 2  # matrix + colorbar
    out = tmp_path / "corr.png"
    save_fig(fig, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_corr_diff_plot_symmetric_limits():
    d = np.zeros((45, 45))
    d[0, 1], d[1, 0] = 0.4, -0.4
    fig = corr_diff_plot(d, "GEANT4 − Gen", vmax=0.25)
    im = fig.axes[0].images[0]
    assert im.norm.vmin == -0.25
    assert im.norm.vmax == 0.25
