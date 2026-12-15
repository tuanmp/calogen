#!/usr/bin/env python
"""Generate LEMURS showers from trained CaloDREAM checkpoints (two stages).

Conditions (``incident_energy``, ``incident_theta``, ``incident_phi``) are read
from the validation file named by ``--config`` (override with ``--val-file``).
``u`` always comes from the energy model — no truth energy ratios are used.

The output carries the same dataset names as the truth file, so
``scripts/evaluate_lemurs.py`` reads it unchanged.

Usage::

    HDF5_USE_FILE_LOCKING=FALSE uv run python scripts/sample/sample_calodream.py \\
        --config configs/calodream/train_lemurs_fcceeallegro_shape.yaml \\
        --energy-ckpt /path/to/energy.ckpt \\
        --shape-ckpt  /path/to/shape.ckpt \\
        --out results/calodream/samples.hdf5 \\
        --n-generate 10000

Writes ``<out>`` (HDF5) and ``<out with .json>`` (provenance, always).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import torch
import yaml
from helper import resize_h5_and_add
from tqdm import tqdm

from calogen.data.data_util import truth_formats
from calogen.data.datasets.calodream import CaloDREAMStats
from calogen.sampler.base import _class_from_str
from calogen.sampler.calodream import CaloDREAMSampler


def now() -> str:
    return time.strftime("%H:%M:%S")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--energy-ckpt", required=True, help="Energy-stage .ckpt")
    p.add_argument("--shape-ckpt", required=True, help="Shape-stage .ckpt")
    p.add_argument("--config", "-c", required=True,
                   help="Training YAML; supplies data args, the validation file and the stats.")
    p.add_argument("--stats", default=None,
                   help="Optional calodream_stats_*.npz; default: use the config's fitted stats.")
    p.add_argument("--val-file", default=None,
                   help="Override data.init_args.val_data_path (conditions source).")
    p.add_argument("--n-generate", type=int, default=None,
                   help="Number of events to generate (default: every row of the validation file).")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--out", required=True, help="Output HDF5 path.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--solver", default=None,
                   help="ODE solver override for both stages (e.g. euler, midpoint, rk4). "
                        "Default: whatever the checkpoints were trained with.")
    p.add_argument("--step-size", type=float, default=None,
                   help="Fixed step size override (t goes 0 -> 1, so steps = 1/step_size).")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        print(f"🔧 RNG seed set to {args.seed}")

    report = {
        "energy_ckpt": args.energy_ckpt,
        "shape_ckpt": args.shape_ckpt,
        "config": args.config,
        "stats_file": args.stats,
        "val_file": args.val_file,
        "out": str(out_path),
        "device": args.device,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "n_requested": args.n_generate,
    }

    handler = None
    n_done = 0
    u0_outside = 0
    sum_etot = 0.0
    sum_einc = 0.0
    t0 = time.time()

    try:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)

        data_kwargs = dict(cfg["data"].get("init_args") or {})
        # Only the test split is needed; never build the memmap cache for it.
        data_kwargs.update(cache_mode="none", num_workers=0,
                           predict_batch_size=args.batch_size)
        if args.val_file is not None:
            data_kwargs["val_data_path"] = args.val_file
        dm = _class_from_str(cfg["data"]["class_path"])(**data_kwargs)
        dm.setup()

        stats = dm.stats
        if args.stats is not None:
            loaded = CaloDREAMStats.load(args.stats)
            same = (
                abs(loaded.mean - stats.mean) <= 1e-4 * max(1.0, abs(stats.mean))
                and abs(loaded.std - stats.std) <= 1e-4 * stats.std
                and np.allclose(loaded.mean_u, stats.mean_u, rtol=1e-4, atol=1e-6)
                and np.allclose(loaded.std_u, stats.std_u, rtol=1e-4, atol=1e-6)
            )
            if not same:
                print("⚠️  --stats differs from the config's fitted stats; using --stats")
            stats = loaded
        report["stats"] = {"mean": float(stats.mean), "std": float(stats.std),
                           "n": int(stats.n)}

        print(f"[{now()}] 🔧 loading checkpoints")
        sampler = CaloDREAMSampler.from_checkpoints(
            args.energy_ckpt, args.shape_ckpt, stats,
            label_vector=tuple(dm.label_vector),
            device=args.device, batch_size=args.batch_size,
        )
        if args.solver is not None or args.step_size is not None:
            for module in (sampler.energy_module, sampler.shape_module):
                kwargs = dict(module.cfm.odeint_kwargs or {})
                if args.solver is not None:
                    kwargs["method"] = args.solver
                if args.step_size is not None:
                    options = dict(kwargs.get("options") or {})
                    options["step_size"] = args.step_size
                    kwargs["options"] = options
                module.cfm.odeint_kwargs = kwargs
            print(f"🔧 odeint override -> {sampler.shape_module.cfm.odeint_kwargs}")
        report["odeint_kwargs"] = sampler.shape_module.cfm.odeint_kwargs

        truth_format = truth_formats[dm.dataset]
        loader = dm.test_dataloader()
        handler = h5py.File(out_path, "w")
        checked = False

        with tqdm(desc="Sampling", unit="evt") as pbar:
            for batch in loader:
                if args.n_generate is not None and n_done >= args.n_generate:
                    break
                k = len(batch["c"])
                if args.n_generate is not None:
                    k = min(k, args.n_generate - n_done)
                conditions = batch["c"][:k]
                energy = batch[truth_format.energy_key][:k]

                if not checked:
                    e = energy.reshape(-1)
                    if float(e.min()) < 1e2 or float(e.max()) > 1e6:
                        print(f"⚠️  incident_energy outside [1e2, 1e6] MeV: "
                              f"[{float(e.min()):.3g}, {float(e.max()):.3g}]")
                    theta = batch["incident_theta"].reshape(-1)
                    if float(theta.min()) < 0.5 or float(theta.max()) > np.pi:
                        print(f"⚠️  incident_theta outside [0.5, pi]: "
                              f"[{float(theta.min()):.3g}, {float(theta.max()):.3g}]")
                    checked = True

                out = sampler.sample(conditions, energy)

                # Same dataset names as the validation file.
                resize_h5_and_add(handler, truth_format.data_key,
                                  out["showers"].numpy())
                resize_h5_and_add(handler, truth_format.energy_key,
                                  energy.reshape(-1).cpu().numpy())
                for key in truth_format.condition_keys:
                    resize_h5_and_add(handler, key,
                                      batch[key][:k].reshape(-1).cpu().numpy())

                n_done += k
                u0_outside += out["u0_outside"]
                sum_etot += float(out["showers"].sum())
                sum_einc += float(energy.sum())
                pbar.update(k)
                pbar.set_postfix(
                    u0_outside=u0_outside,
                    E_ratio=f"{sum_etot / sum_einc:.3f}" if sum_einc else "n/a",
                )

        report["n"] = n_done
        report["u0_outside"] = u0_outside
        report["E_tot_over_E_inc"] = (sum_etot / sum_einc) if sum_einc else None
        print(f"[{now()}] ✅ wrote {n_done} events to {out_path}")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        print(f"[{now()}] ❌ failed:\n{traceback.format_exc()}")
        raise
    finally:
        if handler is not None:
            handler.close()
        report["n"] = report.get("n", n_done)
        report["u0_outside"] = report.get("u0_outside", u0_outside)
        report["elapsed_s"] = round(time.time() - t0, 1)
        json_path = str(out_path.with_suffix(".json"))
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=float)
        print(f"[{now()}] 📄 report -> {json_path}")


if __name__ == "__main__":
    main()
