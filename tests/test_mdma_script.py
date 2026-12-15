import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _small_h5(path, n, seed):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 9, 16, 45), dtype=np.float32)
    for i in range(n):
        k = 3 + (i % 5)
        flat = rng.choice(9 * 16 * 45, size=k, replace=False)
        s[i].reshape(-1)[flat] = rng.uniform(1.0, 100.0, size=k).astype(np.float32)
    with h5py.File(path, "w") as f:
        f["showers"] = s
        f["incident_energy"] = (np.linspace(1e3, 1e5, n) + rng.uniform(0, 100, n)).astype(np.float32)
        f["incident_theta"] = (1.0 + rng.random(n) * 1.0).astype(np.float32)
        f["incident_phi"] = (-3.0 + rng.random(n) * 6.0).astype(np.float32)


def test_sample_script_end_to_end(tmp_path):
    from calogen.data.data_util import truth_formats
    from calogen.eval.io import load_showers
    from calogen.models.mdma import CaloMDMAModule

    train_h5 = tmp_path / "train.h5"; val_h5 = tmp_path / "val.h5"
    _small_h5(train_h5, 8, 0); _small_h5(val_h5, 8, 1)
    GEN = dict(n_dim=4, l_dim_gen=8, hidden_gen=16, num_layers_gen=1, heads_gen=2,
               cond_dim=4, cloudnormgen=False, glu=True, L2=True)
    DISC = dict(n_dim=4, l_dim=8, hidden=16, num_layers=1, heads=4, dropout=0.0,
                cond_dim=4, cloudnorm=False, glu=True, L2=True)
    module = CaloMDMAModule(gen_params=GEN, disc_params=DISC, avg_hit_count=4.0)
    ckpt = tmp_path / "mdma.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams),
                "pytorch-lightning_version": "2.6.1"}, ckpt)
    cfg = {"data": {
        "class_path": "calogen.data.datamodules.mdma.CaloMDMADataModule",
        "init_args": {
            "data_path": str(train_h5), "val_data_path": str(val_h5),
            "batch_size": 4, "dataset": "lemurs",
            "condition_keys": ["incident_theta", "incident_phi"],
            "val_frac": 0.25, "shuffle": False, "num_workers": 0,
            "cache_mode": "none", "fit_n": 8, "fit_chunk": 8,
            "hit_count_bins": 4, "threshold_mev": 0.015,
        },
    }}
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "samples.hdf5"
    env = {**os.environ, "HDF5_USE_FILE_LOCKING": "FALSE"}
    proc = subprocess.run(
        [sys.executable, "scripts/sample/sample_mdma.py", "--ckpt", str(ckpt),
         "--config", str(cfg_path), "--out", str(out), "--n-generate", "4",
         "--batch-size", "4", "--device", "cpu", "--seed", "7"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    with h5py.File(out, "r") as f:
        assert set(f.keys()) == {"showers", "incident_energy", "incident_theta", "incident_phi"}
        assert f["showers"].shape == (4, 9, 16, 45)
    report = json.loads(out.with_suffix(".json").read_text())
    assert report["n"] == 4
    assert "hit_count_mean" in report and "E_tot_over_E_inc" in report
    s = load_showers(str(out), "gen", truth_formats["lemurs"], threshold_mev=0.015)
    assert s.showers.shape[0] == 4
