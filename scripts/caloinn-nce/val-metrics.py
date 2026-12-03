#!/usr/bin/env python
"""Validation metrics for a shower-space classifier checkpoint.

Loads the model and datamodule from a training config (see
``configs/caloinn/clf_lemurs_fcceeallegro_caloxtreme.yaml``), runs the
*validation* split (generator + truth), and reports the same quantities
Lightning logs during training:

* ``val_loss`` — size-weighted BCE over batches (Lightning's ``on_epoch``
  aggregation, because ``self.log`` infers ``batch_size`` from the batch)
* ``val_aucroc``, ``val_brier``, ``val_ece`` (100 equal-width bins, the
  ``caloxtreme_clf`` convention)

The classifier checkpoint may come from this repo or from
``caloxtreme_clf``; ``BaseSampler`` detects a foreign ``_class_path`` and loads
the weights only.

Usage (from the repo root)::

    HDF5_USE_FILE_LOCKING=FALSE uv run python scripts/caloinn-nce/val-metrics.py \\
        --config configs/caloinn/clf_lemurs_fcceeallegro_caloxtreme.yaml \\
        --clf-ckpt /path/to/fcceeallegro-clf-val_aucroc=0.858136-epoch-epoch=318.ckpt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score

from calogen.classifiers.calibration import expected_calibration_error
from calogen.sampler.base import BaseSampler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", required=True,
                        help="Training config with model and data class_path/init_args.")
    parser.add_argument("--clf-ckpt", required=True,
                        help="Classifier checkpoint (.ckpt).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None,
                        help="Optional JSON path for the metrics.")
    args = parser.parse_args()

    sampler = BaseSampler(args.config, args.clf_ckpt, args.device)
    model = sampler.model.eval()
    datamodule = sampler.datamodule

    losses, sizes, logits_parts, y_parts = [], [], [], []
    batch_probs, batch_labels = [], []
    with torch.no_grad():
        for batch in datamodule.val_dataloader():
            # On-the-fly modules run the generator inside get_input_from_batch,
            # so the raw batch must already be on the model device.
            batch = [
                item.to(args.device) if torch.is_tensor(item) else item
                for item in batch
            ]
            X_input, y, _ = model.get_input_from_batch(batch)
            X_input = X_input.to(args.device)
            y = y.to(args.device)
            logits = model(X_input)
            losses.append(
                torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item()
            )
            sizes.append(len(X_input))
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            labels = y.cpu().numpy().reshape(-1)
            logits_parts.append(logits.cpu().numpy().reshape(-1))
            y_parts.append(labels)
            batch_probs.append(probs)
            batch_labels.append(labels)

    logits = np.concatenate(logits_parts)
    y = np.concatenate(y_parts)
    probs = torch.sigmoid(torch.from_numpy(logits)).numpy()

    # caloxtreme_clf logs validation metrics inside ``on_validation_batch_end``
    # with ``on_epoch=True``, so Lightning averages the *per-batch* values
    # (weighted by batch size).  Keep that number for an apples-to-apples
    # comparison, and report the single global ECE as the meaningful one.
    ece_batch_mean = float(np.average(
        [expected_calibration_error(labels, probs_)
         for labels, probs_ in zip(batch_labels, batch_probs)],
        weights=sizes,
    ))

    metrics = {
        "config": args.config,
        "clf_ckpt": args.clf_ckpt,
        "n_samples": int(len(y)),
        "n_batches": int(len(losses)),
        "val_loss": float(np.average(losses, weights=sizes)),
        "val_loss_batch_mean": float(np.mean(losses)),
        "val_aucroc": float(roc_auc_score(y, probs)),
        "val_brier": float(brier_score_loss(y, probs)),
        "val_ece": float(expected_calibration_error(y, probs)),
        "val_ece_batch_mean": ece_batch_mean,
    }
    print(json.dumps(metrics, indent=2))

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
