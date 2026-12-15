# MDMA pure-GAN for LEMURS FCCeeALLEGRO — design spec

Date: 2026-12-15
Status: approved for implementation planning

## Goal

Add a **pure, first-generation GAN** to `calogen` for LEMURS FCCeeALLEGRO
gamma showers: the MDMA point-cloud WGAN-GP from the CaloChallenge 2022
submission (Käch et al., `kaechb/MDMA@NeurIPS`), adapted so that sampling
does not need truth hit counts. It is the base model for a later
NCE rejection-sampling experiment against CaloDREAM; it is *not* a hybrid
flow/VAE.

## Chosen model and source fidelity

Source publication: Käch, Melzer-Pellmann, Krücker, *"Pay Attention to
Mean-Fields for Point Cloud Generation"*, arXiv:2408.04997 (MDMA; CaloChallenge
Dataset 2 results in §2.2, §3, §3.1), with the reference implementation at
`github.com/kaechb/MDMA/tree/NeurIPS` (`models.py`, `fit.py`, `helpers.py`,
`losses.py`, `dataloader_calo.py`, `preprocess_new.py`, `default_calo.yaml`).

Port of the MDMA submission's calibrated configuration:

- `models.py`: `CloudNorm`, `Block`, `Gen`, `Disc`, `MultiheadL2Attention`
  (critic blocks only, when `L2=True`); generator blocks use standard
  dot-product `nn.MultiheadAttention`
- `fit.py`: `MDMA` LightningModule — manual two-optimizer WGAN-GP, gradient
  penalty, deep mean-field matching MSE against the critic's final mean field
  for the first 50,000 outer training steps, generator updated every
  `freq=3` steps, cosine-warmup LR (warmup 2000, 3e6 steps), Adam
  betas `(0, 0.999)`, `eps=1e-14`, `lr=1e-4`, `weight_decay=0`
- `helpers.py`: `MultiheadL2Attention`, `CosineWarmupScheduler`
- `preprocess_new.py`: `DQLinear`/`LinearInterpolatedDistribution`
  de-quantization and Box-Cox energy transform

Deliberate deviations (documented here so they are not silent):

1. **Conditions for LEMURS**: `cond = [log(E_MeV) - 10, (theta - pi/2)/0.5,
   phi/pi, n / avg_hit_count]`, shape `(B, 1, 4)`. The first three channels
   feed the GLU gate in `Block`/`Gen` (`cond[..., :-1]`); the last is the
   hit-count channel consumed by the classifier token path
   (`cond[..., -1:]`). This reduces to MDMA's `[logE-10, n/avg_n]` when
   theta/phi are dropped.
2. **Correct padding masking**: mask True = padded. Padded positions are
   zeroed after embedding and after every block in `Gen` and `Disc`, so
   padding cannot leak through linear biases into the mean-field token or
   the output. The gradient-penalty norm is computed over valid entries only.
   (Upstream code has no such zeroing; its attention `key_padding_mask` is
   respected, but `x_cls = x.sum(1)/avg_n` and post-embedding biases include
   padded positions. Correcting this honors the publication's stated
   permutation equivariance/invariance for variable-length clouds.)
3. **Cardinality at sampling** comes from an empirical `n | log E` table
   (40 equal-count log-E bins, sorted hit counts per bin, fit on the first
   `fit_n` rows of the training file), not from the validation set's truth
   `n`. Validated on held-out data: overall KS 0.0023, mean-decile KS 0.011
   (at the finite-sample noise floor); Poisson is rejected (decile KS up to
   0.19) and negative-binomial is worse than the empirical table.
4. **Point-cloud representation**: hits are cells with
   `E > threshold_mev` (default 0.015, the generator noise cut) on the
   `(R, Phi, Z) = (9, 16, 45)` truth grid. Feature order is
   `[E_enc, z_norm, alpha_norm, r_norm]` (MDMA order `(E, z, alpha, R)`).
   Coordinates are normalized cell indices in `[0, 1)`: for cell index `k`
   the training target is `(k + u_dq) / K`, where `u_dq ∈ [0,1)` is drawn
   from the publication's neighbour-count linear de-quantization density
   (`DQLinear`/`LinearInterpolatedDistribution`):
   `p(u) ∝ n_k + (n_{k+1} - n_k) u` for `z` and `R` (using fitted per-bin
   hit counts, last bin uses `n_{k+1}=n_k` so uniform), and uniform
   `u ~ U(0,1)` for the angular coordinate `alpha` (as upstream
   `DQLinear`). Deterministic/eval targets use `u = 0.5`; decoding floors
   `coord * K` and clamps to `[0, K-1]`. Generated points landing in the
   same cell are summed (scatter-add), preserving deposited energy.
   Normalizing to `[0,1)` is an exact affine reparameterization of the
   upstream scaled voxel-index coordinate.
5. **Energy feature**: `sklearn.preprocessing.PowerTransformer(method="box-cox",
   standardize=True)` fit on hit energies from the fit window; stats store
   `boxcox_lambda`, `energy_mean`, `energy_scale`, and inverse-transform
   clamps to `>= 0`. (Matches `ScalerBaseNew`'s first transformer in
   `evaluate.py`/`fit.py`.)
6. **Source-code bugs corrected in the port** (no behaviour change for the
   MDMA setting intended, only consistency/validity):
   - Upstream `Block.cond_cls` is built with `in_features=cond_dim` but
     called on `cond[..., :1]`; our `cond_cls` takes `cond_dim - 1` and is
     called on `cond[..., :-1]` (identical to the energy-only gate when
     `cond_dim=2`).
   - `MultiheadL2Attention` in `helpers.py` sums over the query sequence
     dimension; our version computes the proper `softmax @ V` (identical
     for the single mean-field query).
   - Upstream `Gen`/`Disc` embed bias on zero-padded points can leak into
     the initial mean-field; we zero padded positions after each layer.
   - Upstream GP norm includes padded entries; we sum squared grads over
     valid entries only.
7. **Omitted upstream knobs**: no min/max output clamping (decode clamps
   coordinates to `[0, 1]` and energy `>= 0`), no SWA, no random
   `int_alpha` rotation modulo 16 applied at output in `sampleandscale` (phi
   is a conditioned coordinate on the fixed LEMURS grid), no energy-response
   loss (`E_loss` was `false` in `default_calo.yaml`), no length-bucketed
   sampling (batches use batch-max padding; config batch size 64 mirrors
   upstream effective `batch_size//2`).
8. **Critic normalization**: matches the calibrated `default_calo.yaml`
   (`weightnorm=false`, spectral-normalize critic): `MultiheadL2Attention`
   (spectral-norm q/k/v/out linears) for critic blocks, plus spectral-norm
   `embbed`, `embbed_cls`, `out`, and all Block linear layers; upstream leaves
   `Disc.fc1`/`fc2` as plain `nn.Linear`, and so do we. Generator uses plain
   linears with GLU on and standard dot-product attention. The upstream unused
   `weightnorm` branch and dead `fc0_cls` are omitted.

## Data path

- **Stats** (`MDMAStats`): fitted on the first `fit_n` (default 100,000)
  rows of the training file, content-addressed cache `.npz`, corrupt or
  version-mismatched cache raises `ValueError` (same convention as
  `CaloDREAMStats`). Contains Box-Cox triple, `avg_hit_count`, `n_fit`,
  coordinate occupancy histograms `z_counts (45,)`, `alpha_counts (16,)`,
  `r_counts (9,)` for the DQ density, and `HitCountTable` arrays.
- **Dataset**: mirrors `CaloDREAMDataset` — source read is batched via
  `__getitems__`, split/RandomState(42) logic identical, memmap cache
  support via `MemmapMixin`. Per-sample dict:
  `{"points": (N_i,4), "cond": (4,), "hit_count": scalar int64,
  "incident_energy": (1,), "incident_theta": (1,), "incident_phi": (1,)}`.
  Raw conditions are shipped under truth-format names.
- **Collate**: `mdma_collate` pads variable-length point clouds to batch max,
  `mask` True = pad, stacks all other keys.
- **DataModule**: `CaloMDMADataModule` mirrors `CaloDREAMDataModule`
  (memmap cache, split, test loader over the validation file), adds
  `threshold_mev` and `hit_count_bins`, and passes `collate_fn=mdma_collate`.

## Model module

`CaloMDMAModule(BaseGenerativeModule)` (`plugin_name = "mdma"`),
manual optimization (`automatic_optimization = False`):

- `Gen(**gen_params, avg_n)` and `Disc(**disc_params, avg_n)`;
  `avg_hit_count` is synced from the datamodule's fitted stats at
  `on_fit_start` and stored in hparams.
- Training step: critic every step with WGAN loss + `lambda_gp=100` GP;
  generator every `gen_every=3` steps with `-mean(critic(fake))` plus
  `MSE(mean_field_fake, mean_field_real.detach())` while the module's explicit
  outer-step counter `self.step < mean_field_steps=50000` (mirrors upstream
  `MDMA.step`; incremented once per `training_step`). Adam for generator,
  AdamW for critic (`lr=1e-4`, `betas=(0, 0.999)`, `eps=1e-14`,
  `weight_decay=0`), `CosineWarmupScheduler(warmup=2000, max_iters=3_000_000)`
  stepped each training step.
- Validation: generate from the validation batch with its mask and truth-n
  condition, log mean over the 4 encoded features of the 1-D Wasserstein-1
  distance between sorted real and generated values as `val_loss`
  (plus `val_w1_feature_{i}`). This is a calogen monitoring proxy, not
  MDMA's histogram-based `w1p` in `fit.py`; used for monitoring/top-k
  checkpoints only.
- `sample_points(mask, cond) -> (B, N, 4)`: draws noise with `mask`ed
  entries zeroed, runs `gen_net` in inference mode.
- `log_prob` raises `NotImplementedError` (GAN has no density).

## Sampling

`MDMASampler(model, stats, threshold_mev, device, batch_size)`:

1. `n ~ HitCountTable.sample(E)` per event (no truth `n`).
2. `cond = [encode_conditions(E, theta, phi), n / avg_hit_count]`;
   `mask = arange(Nmax) >= n[:, None]` True = pad.
3. `points = model.sample_points(mask, cond)`.
4. Decode: inverse Box-Cox `clamp_min(0)`, coordinates
   `floor(clamp(coord,0,1) * K)` per axis, scatter-add into
   `(B, R=9, Phi=16, Z=45)` physical MeV showers.
5. Return `{"showers": (B,9,16,45) float32 MeV, "hit_count": (B,) int32,
   "occupied_cells": (B,) int32}`.

`scripts/sample/sample_mdma.py` mirrors `sample_calodream.py`: reads
conditions from the validation file via the config's datamodule
(`cache_mode="none"`), writes an HDF5 with the truth dataset names
(`showers`, `incident_energy`, `incident_theta`, `incident_phi`) plus a JSON
report (`n`, `hit_count_mean`, `occupied_cells_mean`, `E_tot_over_E_inc`,
elapsed, seed, ckpt, stats).

## Out of scope

- NCE rejection sampling / score calibration (separate Phase 3 experiment).
- SWA, response loss, point-cloud rotation augmentation, non-LEMURS datasets.
- CaloDREAM / existing model files: only `calogen/sampler/__init__.py` is
  modified (export), plus new mdma files and one gitignored training config.
