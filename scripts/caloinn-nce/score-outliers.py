#!/usr/bin/env python
"""Score a classifier checkpoint and save the outlier showers.

Same scoring loop as ``score-dist.py`` (truth vs generator, ``y_hat`` and
``y`` per batch), but without the plotting: it reports the standard
classifier metrics and optionally writes the showers whose score falls
outside a ``[min, max]`` band.

Because the generated sample is drawn *inside* ``get_input_from_batch``, the
classifier is asked for it (``return_samples=True``) so the saved showers are
exactly the ones that received the scores.

Outputs (``--out-dir``):

* ``scores.npz``   ``y_hat``, ``y`` — readable by ``score-dist.py --plot-only``
* ``metrics.json`` ``aucroc`` / ``brier`` / ``ece`` and counts
* ``outliers_truth.h5``, ``outliers_gen.h5`` (with ``--save-outliers``):
  ``showers`` ``(N, R, Phi, Z)`` in MeV, ``incident_energy`` in MeV (the
  truth-file key), ``scores``, ``label``
* ``report.json``  full provenance (config, checkpoint, thresholds, paths)

Only shower-space classifiers are supported for ``--save-outliers``
(``CaloINNCLF``, ``InternalShowerNCE``, ``HLFShowerNCE``,
``LemursPhysicalShowerNCE``); latent NCE estimators have no shower to save.

Usage (from the repo root)::

    HDF5_USE_FILE_LOCKING=FALSE uv run python scripts/caloinn-nce/score-outliers.py
        --clf-config configs/caloinn/clf_lemurs_fcceeallegro_onthefly.yaml
        --clf-ckpt /path/to/classifier.ckpt
        --out-dir run/caloinn-nce-score-outliers
        --eval-mode --save-outliers --outlier-min-score 0.01 --outlier-max-score 0.99
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from sklearn.metrics import brier_score_loss, roc_auc_score
from tqdm import tqdm

# scripts/sample/helper.py is not part of the installed package; put it on the
# path so this file works when run directly (as score-dist.py is).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sample"))
from helper import inv_transform_caloinn, resize_h5_and_add  # noqa: E402

from calogen.classifiers.calibration import expected_calibration_error  # noqa: E402
from calogen.core.postprocess import unnormalize_layers  # noqa: E402
from calogen.sampler.base import _class_from_str  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model / data loading (mirrors score-dist.py)
# ---------------------------------------------------------------------------
def load_clf(config, checkpoint, device, batch_size=1024):
    """Initialize the classifier model from the config and checkpoint."""
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)

    model_class_path = cfg["model"]["class_path"]
    model_class = _class_from_str(model_class_path)
    print(f"Loading model from {checkpoint}...")
    model = model_class(**cfg["model"]["init_args"])
    if hasattr(model, "load_classifier_weights"):
        # Head-only load: works for checkpoints that do not embed the generator
        # (converted caloxtreme checkpoints) and for native ones.
        model.load_classifier_weights(checkpoint)
    else:
        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["state_dict"])
    model.to(device)
    model.eval()

    print(f"Loading data module {cfg['data']['class_path']}...")
    data_module_class_path = cfg["data"]["class_path"]
    data_module_class = _class_from_str(data_module_class_path)
    cfg["data"]["init_args"]["predict_batch_size"] = batch_size
    data_module = data_module_class(**cfg["data"]["init_args"])
    data_module.setup(stage="test")
    return model, data_module


# ---------------------------------------------------------------------------
# Outlier bookkeeping
# ---------------------------------------------------------------------------
class OutlierSink:
    """Append outlier showers to ``outliers_{truth,gen}.h5``.

    Rows arrive in batches as flat arrays (classifier space); they are mapped
    to the truth-file layout (``showers`` ``(N, R, Phi, Z)`` + energy, MeV)
    before being written.  One file per label so existing readers
    (``calogen.eval.io.load_showers``, ``show_events.py``) work untouched.
    """

    def __init__(self, out_dir, clf, truth_format, layer_boundaries,
                 min_score, max_score, mode, provenance=None):
        self.out_dir = Path(out_dir)
        self.clf = clf
        self.truth_format = truth_format
        self.layer_boundaries = layer_boundaries
        self.min_score = min_score
        self.max_score = max_score
        self.mode = mode
        self.provenance = dict(provenance or {})
        self.handlers = {}
        self.paths = {}
        self.counts = {"truth": 0, "gen": 0}

    # -- conversion ------------------------------------------------------
    def _to_truth_grid(self, samples, c, labels, space):
        """Map classifier-space samples to truth-grid showers (MeV) + energy."""
        if space == "physical_mev":
            # Already the raw truth-file representation.
            showers = self.truth_format.unflatten_showers(
                samples.detach().cpu().numpy().astype(np.float32)
            )
            energy = self.truth_format.format_energy(
                c.detach().cpu().numpy().astype(np.float32).reshape(-1)
            )
            return showers, energy

        if space != "internal":
            raise ValueError(f"Unknown sample space {space!r}")
        if self.layer_boundaries is None:
            raise ValueError(
                "layer_boundaries unavailable; cannot convert the internal "
                "CaloINN representation to physical showers."
            )

        # Internal CaloINN representation: [cells | extra_dims], c in GeV.
        c_gev = c.detach().to(device=samples.device, dtype=torch.float32)
        x = samples.detach().to(torch.float32)
        x_gev = torch.zeros(
            (x.shape[0], x.shape[1] - (len(self.layer_boundaries) - 1)),
            dtype=x.dtype, device=x.device,
        )

        is_truth = labels.reshape(-1) > 0.5
        if is_truth.any():
            # Exact inverse of data_util.preprocess: no quantile cut, so the
            # saved truth showers match the input file.
            x_gev[is_truth] = unnormalize_layers(
                x[is_truth], c_gev[is_truth], self.layer_boundaries
            )
        if (~is_truth).any():
            # Generator showers follow the usual postprocessing convention
            # (width-noise subtraction + quantile cut).
            data = self.clf.generator.post_process_decoded(x[~is_truth], c_gev[~is_truth])
            n_layers = len(self.layer_boundaries) - 1
            x_gev[~is_truth] = torch.cat(
                [data[f"layer_{i}"] for i in range(n_layers)], dim=1
            )

        showers, energy = inv_transform_caloinn(
            x_gev.cpu().numpy(), c_gev.cpu().numpy(), self.truth_format
        )
        return showers.astype(np.float32), energy

    # -- writing ---------------------------------------------------------
    def _handler(self, name):
        if name not in self.handlers:
            path = self.out_dir / f"outliers_{name}.h5"
            handler = h5py.File(path, "w")
            handler.attrs["min_score"] = self.min_score
            handler.attrs["max_score"] = self.max_score
            handler.attrs["mode"] = self.mode
            for key, value in self.provenance.items():
                handler.attrs[key] = value
            self.handlers[name] = handler
            self.paths[name] = str(path)
        return self.handlers[name]

    def add(self, samples, c, scores, labels, space):
        """Write the rows of one batch that passed the score selection."""
        labels = labels.reshape(-1)
        scores = scores.reshape(-1)
        if self.mode == "outside":
            keep = (scores < self.min_score) | (scores > self.max_score)
        else:
            keep = (scores >= self.min_score) & (scores <= self.max_score)
        if not bool(keep.any()):
            return

        showers, energy = self._to_truth_grid(
            samples[keep], c[keep].reshape(-1, 1), labels[keep], space
        )
        kept_scores = scores[keep].detach().cpu().numpy().astype(np.float32)
        kept_labels = labels[keep].detach().cpu().numpy().astype(np.float32)

        for value, name in ((1.0, "truth"), (0.0, "gen")):
            subset = kept_labels == value
            if not subset.any():
                continue
            handler = self._handler(name)
            resize_h5_and_add(handler, "showers", showers[subset])
            resize_h5_and_add(handler, self.truth_format.energy_key, energy[subset])
            resize_h5_and_add(handler, "scores", kept_scores[subset])
            resize_h5_and_add(handler, "label", kept_labels[subset])
            self.counts[name] += int(subset.sum())

    def close(self):
        for handler in self.handlers.values():
            handler.close()
        self.handlers = {}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _to_device(batch):
    """Move a tuple/list/dict batch to the model device."""
    if isinstance(batch, dict):
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    if isinstance(batch, (tuple, list)):
        return type(batch)(v.to(device) if torch.is_tensor(v) else v for v in batch)
    return batch


@torch.inference_mode()
def get_score(clf, dm, eval_mode=False, multiplier=1, save_outliers=False,
              lower_threshold=0.01, upper_threshold=0.99, outlier_mode="outside",
              sink=None, loader="test", max_batches=None):
    """Score the (truth, generator) pairs of a dataloader.

    Same signature and return value as ``score-dist.get_score`` (``y_hat``,
    ``y`` as 1-D numpy arrays), with the outlier hand-off added: when
    ``save_outliers`` is set, ``sink`` receives the raw samples behind every
    selected score.
    """
    clf.train()
    if eval_mode:
        clf.eval()

    if save_outliers:
        assert sink is not None, "sink must be provided if save_outliers is True."
        assert lower_threshold < upper_threshold, (
            "lower_threshold must be less than upper_threshold."
        )
        if not hasattr(clf, "convert_func"):
            raise TypeError(
                f"{type(clf).__name__} is not a shower-space classifier (no "
                "convert_func); --save-outliers only works for classifiers "
                "that score showers."
            )

    dataloader = dm.test_dataloader() if loader == "test" else dm.val_dataloader()

    y_hat = []
    y = []
    for i in range(multiplier):
        for batch_idx, batch in enumerate(
            tqdm(dataloader, desc=f"Scoring pass {i + 1}", unit="batch")
        ):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch = _to_device(batch)

            if save_outliers:
                X_batch, y_batch, _, extra = clf.get_input_from_batch(
                    batch, return_samples=True
                )
            else:
                X_batch, y_batch, _ = clf.get_input_from_batch(batch)

            probs = torch.sigmoid(clf(X_batch)).reshape(-1)
            labels = y_batch.reshape(-1).float()
            y_hat.append(probs.cpu())
            y.append(labels.cpu())

            if save_outliers:
                sink.add(extra["samples"], extra["c"], probs, labels, extra["space"])

    return torch.cat(y_hat).numpy(), torch.cat(y).numpy()


def compute_metrics(y_hat, y):
    """The quantities Lightning logs, computed once over all scores."""
    return {
        "n_samples": int(len(y)),
        "n_truth": int(np.sum(y > 0.5)),
        "n_gen": int(np.sum(y <= 0.5)),
        "aucroc": float(roc_auc_score(y, y_hat)),
        "brier": float(brier_score_loss(y, y_hat)),
        "ece": float(expected_calibration_error(y, y_hat)),
        "score_mean": float(np.mean(y_hat)),
        "score_std": float(np.std(y_hat)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clf-config", required=True,
                   help="Classifier training config (YAML) with model and data class_path/init_args.")
    p.add_argument("--clf-ckpt", required=True,
                   help="Path to the classifier checkpoint.")
    p.add_argument("--batch-size", type=int, default=1024,
                   help="Scoring batch size (default 1024).")
    p.add_argument("--out-dir", required=True, help="Output directory.")
    p.add_argument("--eval-mode", action="store_true",
                   help="Score with dropout disabled (default keeps train() mode).")
    p.add_argument("--multiplier", type=int, default=1,
                   help="Number of scoring passes over the split (default 1).")
    p.add_argument("--loader", choices=("test", "val"), default="test",
                   help="Split to score (default test).")
    p.add_argument("--save-outliers", action="store_true",
                   help="Write outlier showers to HDF5 (shower-space classifiers only).")
    p.add_argument("--outlier-min-score", type=float, default=0.01,
                   help="Lower score threshold (default 0.01).")
    p.add_argument("--outlier-max-score", type=float, default=0.99,
                   help="Upper score threshold (default 0.99).")
    p.add_argument("--outlier-mode", choices=("outside", "inside"), default="outside",
                   help="Save scores outside (default) or inside the [min, max] band.")
    p.add_argument("--max-batches", type=int, default=None,
                   help="Stop after this many batches per pass (smoke tests).")
    args = p.parse_args()

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "clf_config": args.clf_config,
        "clf_ckpt": args.clf_ckpt,
        "out_dir": args.out_dir,
        "loader": args.loader,
        "eval_mode": args.eval_mode,
        "multiplier": args.multiplier,
        "max_batches": args.max_batches,
        "save_outliers": args.save_outliers,
        "outlier_min_score": args.outlier_min_score,
        "outlier_max_score": args.outlier_max_score,
        "outlier_mode": args.outlier_mode,
    }

    clf, dm = load_clf(args.clf_config, args.clf_ckpt, device, args.batch_size)

    truth_format = getattr(dm, "truth_format", None)
    layer_boundaries = getattr(dm, "layer_boundaries", None)
    if layer_boundaries is None:
        # Datamodules that only serve raw showers (e.g. RawShowerDataModule)
        # still have the geometry on the classifier's generator.
        layer_boundaries = getattr(
            getattr(clf, "generator", None), "layer_boundaries", None
        )
    if args.save_outliers:
        if truth_format is None:
            raise SystemExit(
                f"Data module {type(dm).__name__} does not expose truth_format; "
                "cannot write showers in truth-file form."
            )
        if truth_format.showers_grid_shape is None:
            print("warning: truth format has no shower grid; writing flat showers.")

    sink = None
    if args.save_outliers:
        sink = OutlierSink(
            output_dir, clf, truth_format, layer_boundaries,
            args.outlier_min_score, args.outlier_max_score, args.outlier_mode,
            provenance={
                "clf_config": str(args.clf_config),
                "clf_ckpt": str(args.clf_ckpt),
            },
        )

    try:
        y_hat, y = get_score(
            clf, dm,
            eval_mode=args.eval_mode,
            multiplier=args.multiplier,
            save_outliers=args.save_outliers,
            lower_threshold=args.outlier_min_score,
            upper_threshold=args.outlier_max_score,
            outlier_mode=args.outlier_mode,
            sink=sink,
            loader=args.loader,
            max_batches=args.max_batches,
        )
    finally:
        if sink is not None:
            sink.close()

    np.savez_compressed(output_dir / "scores.npz", y_hat=y_hat, y=y)

    metrics = compute_metrics(y_hat, y)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    report["metrics"] = metrics
    report["scores"] = str(output_dir / "scores.npz")
    report["metrics_path"] = str(output_dir / "metrics.json")
    if sink is not None:
        report["outliers"] = {
            "counts": sink.counts,
            "files": sink.paths,
        }

    with open(output_dir / "report.json", "w") as f:
        json.dump(report, f, indent=4)

    print(json.dumps(metrics, indent=2))
    if sink is not None:
        print(f"Saved outliers: {sink.counts} -> {sink.paths}")


if __name__ == "__main__":
    main()
