#!/usr/bin/env python
"""Generate LEMURS showers from trained MDMA checkpoints.

Conditions (``incident_energy``, ``incident_theta``, ``incident_phi``) are read
from the validation file named by ``--config`` (override with ``--val-file``).
The output carries the same dataset names as the truth file, so
``scripts/evaluate_lemurs.py`` reads it unchanged.

Usage::

    HDF5_USE_FILE_LOCKING=FALSE uv run python scripts/sample/sample_mdma.py \\
        --ckpt /path/to/mdma.ckpt \\
        --config configs/mdma/train_lemurs.yaml \\
        --out results/mdma/samples.hdf5 \\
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
from calogen.sampler.base import _class_from_str
from calogen.sampler.mdma import MDMASampler


def now() -> str:
    return time.strftime("%H:%M:%S")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", required=True, help="MDMA .ckpt")
    p.add_argument("--config", "-c", required=True,
                   help="Training YAML; supplies data args, the validation file and the stats.")
    p.add_argument("--val-file", default=None,
                   help="Override data.init_args.val_data_path (conditions source).")
    p.add_argument("--n-generate", type=int, default=None,
                   help="Number of events to generate (default: every row of the validation file).")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--num-workers", type=int, default=1,
                   help="DataLoader worker processes for prefetching validation batches.")
    p.add_argument("--out", required=True, help="Output HDF5 path.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)
        print(f"🔧 RNG seed set to {args.seed}")
    else:
        rng = None

    report = {
        "ckpt": args.ckpt,
        "config": args.config,
        "val_file": args.val_file,
        "out": str(out_path),
        "device": args.device,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "n_requested": args.n_generate,
    }

    handler = None
    n_done = 0
    sum_etot = 0.0
    sum_einc = 0.0
    sum_hits = 0.0
    sum_occ = 0.0
    t0 = time.time()

    try:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)

        data_kwargs = dict(cfg["data"].get("init_args") or {})
        # Only the test split is needed; never build the memmap cache for it.
        # Worker prefetching overlaps CPU validation-batch loading with GPU sampling.
        data_kwargs.update(cache_mode="none", num_workers=args.num_workers,
                           predict_batch_size=args.batch_size)
        if args.val_file is not None:
            data_kwargs["val_data_path"] = args.val_file
        dm = _class_from_str(cfg["data"]["class_path"])(**data_kwargs)
        dm.setup()

        stats = dm.stats
        report["stats"] = {
            "mean": float(stats.energy_mean),
            "std": float(stats.energy_scale),
            "avg_hit_count": float(stats.avg_hit_count),
            "n_fit": int(stats.n_fit),
        }

        print(f"[{now()}] 🔧 loading checkpoint")
        sampler = MDMASampler.from_checkpoint(
            args.ckpt, stats, threshold_mev=dm.threshold_mev,
            device=args.device, batch_size=args.batch_size,
        )

        truth_format = truth_formats[dm.dataset]
        loader = dm.test_dataloader()
        handler = h5py.File(out_path, "w")

        with tqdm(desc="Sampling", unit="evt") as pbar:
            for batch in loader:
                if args.n_generate is not None and n_done >= args.n_generate:
                    break
                batch_len = int(batch[truth_format.energy_key].shape[0])
                k = batch_len
                if args.n_generate is not None:
                    k = min(k, args.n_generate - n_done)

                E = batch[truth_format.energy_key][:k]
                theta = batch["incident_theta"][:k]
                phi = batch["incident_phi"][:k]
                out = sampler.sample(E, theta, phi, rng=rng)

                # Same dataset names as the validation file.
                resize_h5_and_add(handler, truth_format.data_key,
                                  out["showers"].numpy())
                resize_h5_and_add(handler, truth_format.energy_key,
                                  E.reshape(-1).cpu().numpy())
                resize_h5_and_add(handler, "incident_theta",
                                  theta.reshape(-1).cpu().numpy())
                resize_h5_and_add(handler, "incident_phi",
                                  phi.reshape(-1).cpu().numpy())

                n_done += k
                sum_etot += float(out["showers"].sum())
                sum_einc += float(E.sum())
                sum_hits += float(out["hit_count"].sum())
                sum_occ += float(out["occupied_cells"].sum())
                pbar.update(k)
                pbar.set_postfix(
                    E_ratio=f"{sum_etot / sum_einc:.3f}" if sum_einc else "n/a",
                    hits=f"{sum_hits / n_done:.1f}" if n_done else "n/a",
                )

        report["n"] = n_done
        report["hit_count_mean"] = (sum_hits / n_done) if n_done else None
        report["occupied_cells_mean"] = (sum_occ / n_done) if n_done else None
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
        report["hit_count_mean"] = report.get(
            "hit_count_mean", (sum_hits / n_done) if n_done else None)
        report["occupied_cells_mean"] = report.get(
            "occupied_cells_mean", (sum_occ / n_done) if n_done else None)
        report["E_tot_over_E_inc"] = report.get(
            "E_tot_over_E_inc", (sum_etot / sum_einc) if sum_einc else None)
        report["elapsed_s"] = round(time.time() - t0, 1)
        json_path = str(out_path.with_suffix(".json"))
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=float)
        print(f"[{now()}] 📄 report -> {json_path}")


if __name__ == "__main__":
    main()
