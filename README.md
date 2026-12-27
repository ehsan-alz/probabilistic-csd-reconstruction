# probabilistic-csd-reconstruction

**Separating where to measure from what is measured: charge stability
diagram reconstruction in double quantum dots.**

E. Alizadeh Kashtiban, T. Fujita, A. Oiwa — The University of Osaka
(Graduate School of Science and SANKEN). Code for the paper of the same
title (preprint link to follow).

The charge configuration of a double quantum dot is set by the transition
lines of its charge stability diagram (CSD), yet a raster scan measures the
whole (V₁, V₂) plane, most of it Coulomb-blockaded. This repository locates
the lines in **two steps**:

1. **Line prediction.** The plane is measured along a few one-dimensional
   rays from one corner. A U-Net, trained only on simulated devices whose
   transition-line labels are exact, turns those traces into a per-pixel
   probability that a transition line passes through each pixel; a
   threshold chosen on validation devices binarizes it.
2. **Line verification.** Short local sweeps (half-width ±w pixels) are
   measured across the predicted lines only, and a pixel is kept as a line
   pixel only where the charge-sensor signal itself shows an abrupt step.
   A false prediction is rejected by the measurement; a line the network
   misses entirely is not swept and is lost.

The network decides **where** to measure; the charge sensor decides
**what** is a transition line. In this work both steps run on noise-free
simulated devices (constant-capacitance model, QArray); Step 2 is designed
to run on a real device, which has not yet been done.

![Step 1 and Step 2 on one test device: rays and predicted lines, the swept strip, three traces with their step values, and the retained lines.](docs/figures/two_step_detection.png)

*Verification on one test device. (a) Rays and predicted lines (Step 1).
(b), (c) The strip swept around the predicted lines and three traces.
(d)–(i) Signal along the traces and its step value against the threshold
(dashed): the purple trace crosses a true line (kept) and a false
prediction (rejected). (j)–(l) All measured points and the retained lines
(dark blue) with the true lines (red dots). Drawn with the original input
scaling; with the scaling used for the scores below, one swept pixel of this
device changes.*

## Install

```bash
git clone https://github.com/ehsan-alz/probabilistic-csd-reconstruction
cd probabilistic-csd-reconstruction
pip install -r requirements.txt        # or:  pip install -e .
```

## How the input is normalized

The signal channel is scaled to [0, 1] per device. The paper's networks were
trained and scored with two different scalings:

| | minimum and maximum taken from |
|---|---|
| **training** (and the choice of epoch and probability threshold) | the complete simulated diagram |
| **inference** (every score below, and the choice of q in Step 2) | the measured ray pixels only |

The complete diagram is known only in simulation; a sparse measurement does
not provide its extrema. The scores were first computed with the
complete-diagram scaling for the test inputs too. They were therefore computed
again from the same saved networks, without retraining, using measured pixels
only: F1@1 changes by at most 0.002 at any budget (8 × 60: 0.817 to 0.816;
Step 2 at ±2 px: 0.912 to 0.911). Old and new values are in
`reproduce/reported_vs_measured.csv`.

The code now scales by the measured pixels everywhere, training included, and
refuses splits scaled the old way; `tests/test_normalisation.py` checks that no
unmeasured pixel can reach the network.

As a check, the 8 × 60 network was retrained with four seeds per scaling
(`run_25`, `run_26`; `reproduce/retraining_8x60_statistics.json`). The
converged networks give a test F1@1 of 0.812 ± 0.006 (complete diagram, three
of four runs converged) and 0.805 ± 0.007 (measured pixels, four of four, although
two of these collapsed after their best epoch). The difference is small, but so
few runs do not show that the scalings are equivalent.

## Reproduce the paper from the saved networks

This is the route to the numbers below. It trains nothing.

**Files that are not in Git.** The original run folder (the 15 networks, their
splits and `comparison.csv`) and the simulated devices are too large for this
repository. They are archived on Zenodo:
[10.5281/zenodo.25688524](https://doi.org/10.5281/zenodo.25688524). Download
`networks_and_splits.zip` and `simulated_devices.zip` and unpack both in the
project root; they fill `results/4-5-6-7-8_rays_40-50-60_points_500_samples/`
and `data/_device_pools/`. Then check the networks and splits:

```bash
sha256sum -c reproduce/SHA256SUMS
```

Then, on the CPU as for the paper (a GPU changes the fourth decimal):

```bash
export CUDA_VISIBLE_DEVICES=-1             # PowerShell: $env:CUDA_VISIBLE_DEVICES = "-1"
python scripts/run_27_rescore_measured.py  # Step 1, all 15 budgets
python scripts/run_19_two_step.py          # Step 2
python scripts/run_23_equal_seeds.py       # its uniform-grid baseline
python scripts/run_9_update_readme.py      # rewrites the Step 1 table below
```

The output goes to
`results/4-5-6-7-8_rays_40-50-60_points_500_samples_rescored_measured/`.
Compare `comparison.csv`, `two_step/table.csv` and `two_step/equal_seeds.csv`
there with the copies in `reproduce/`, which also holds the study
configuration (`config_8_rays_60_points.json`; the other budgets differ only in
`n_rays` and `n_points`) and the choice of training seeds
(`retrain_collapsed.json`). The software versions are in
`reproduce/environment.txt`.

## Run the study from scratch

```bash
python scripts/run_0_full_sweep.py         # Step 1: simulate, train, score
export CSD_RUN=<the folder it wrote under results/>
python scripts/run_19_two_step.py          # Step 2
python scripts/run_23_equal_seeds.py
```

This does **not** give the paper's networks back: the code now trains with
measured-pixel scaling and with gradient clipping, which the paper's runs did
not use, and training on a GPU is not repeatable even with a fixed seed. Some
trainings do not converge (validation F1@1 below 0.55);
`run_10_retrain_collapsed.py` holds the rule used for them.

Every script, including the side studies, is described in
**[`scripts/README.md`](scripts/README.md)**. `results/` is not tracked.

<!-- RESULTS:BEGIN -->

<!-- Generated by scripts/run_9_update_readme.py — do not edit by hand. -->

## Results

From `results/4-5-6-7-8_rays_40-50-60_points_500_samples_rescored_measured/`. 15 measurement budgets, 500 training and 50 held-out devices (disjoint by device ID, seed 12345), 100 × 100 px diagrams.

### Every budget

| rays × points | coverage (%) | threshold | precision | recall | F1@0 | F1@1 |
|---|---|---|---|---|---|---|
| 4 × 40 | 1.57 | 0.6 | 0.617 | 0.715 | 0.333 | 0.658 |
| 5 × 40 | 1.94 | 0.6 | 0.625 | 0.813 | 0.362 | 0.701 |
| 6 × 40 | 2.33 | 0.4 | 0.683 | 0.802 | 0.378 | 0.734 |
| 7 × 40 | 2.72 | 0.3 | 0.700 | 0.819 | 0.397 | 0.747 |
| 8 × 40 | 3.11 | 0.6 | 0.748 | 0.829 | 0.426 | 0.783 |
| 4 × 50 | 1.95 | 0.5 | 0.628 | 0.756 | 0.349 | 0.682 |
| 5 × 50 | 2.44 | 0.7 | 0.708 | 0.773 | 0.394 | 0.736 |
| 6 × 50\* | 2.94 | 0.7 | 0.625 | 0.711 | 0.344 | 0.660 |
| 7 × 50 | 3.42 | 0.7 | 0.696 | 0.796 | 0.396 | 0.739 |
| 8 × 50 | 3.88 | 0.7 | 0.786 | 0.814 | 0.448 | 0.795 |
| 4 × 60 | 2.35 | 0.6 | 0.623 | 0.733 | 0.346 | 0.668 |
| 5 × 60\* | 2.96 | 0.5 | 0.674 | 0.809 | 0.393 | 0.730 |
| 6 × 60 | 3.52 | 0.6 | 0.731 | 0.822 | 0.421 | 0.771 |
| 7 × 60\* | 4.10 | 0.4 | 0.756 | 0.837 | 0.438 | 0.789 |
| **8 × 60**\* | 4.66 | 0.6 | 0.805 | 0.835 | 0.468 | **0.816** |

Budgets marked \* were retrained from a different random initialisation.

The threshold is not 0.5 and is not tuned on the test devices: it is chosen on a validation split carved out of the training devices and stored in the checkpoint.

### Tolerance sweep — 8 rays × 60 points

| τ | precision@τ | recall@τ | F1@τ | coverage@τ |
|---|---|---|---|---|
| 0 | 0.411 | 0.553 | 0.468 | 4.66 % |
| **1** | 0.805 | 0.835 | **0.816** | 18.91 % |
| 2 | 0.905 | 0.911 | 0.904 | 33.12 % |
| 3 | 0.947 | 0.950 | 0.945 | 47.37 % |

`coverage@τ` is how far the measurement itself reaches at that tolerance: the fraction of the plane within τ pixels of a measured pixel. At τ = 0 it is the plain coverage, 4.66 %. Read the two columns together — a tolerant score is only evidence of recovery while the tolerance stays small against the plane.

Per-device spread at this budget: F1@1 mean 0.816, sd 0.138, min 0.283, max 0.945 over 50 held-out devices. Pixel accuracy is not reported as a result — predicting no line anywhere already scores 92.9 %.

<!-- RESULTS:END -->

## Step 2 results — local sweeps around the prediction

From `reproduce/two_step_table.csv` (`run_19_two_step.py`) and
`reproduce/two_step_equal_seeds.csv` (`run_23_equal_seeds.py`).
8 rays × 60 points, 50 held-out test devices; measured = fraction of the
plane measured by the rays and the sweeps together. Every step detector
(guided sweeps, uniform-grid sweeps, raster, full scan) keeps the pixels
whose step value exceeds the q-quantile of that device's step values; the
quantile level q is chosen on the 75 validation devices for each method
and setting, so the numerical threshold is computed per device. The test
devices only report.

| method | measured (%) | precision | recall | F1@1 |
|---|---|---|---|---|
| U-Net prediction (Step 1) | 4.7 | 0.805 | 0.835 | 0.816 |
| U-Net-guided local sweeps, ±1 px | 25.8 | 0.940 | 0.815 | 0.870 |
| uniform-grid local sweeps, every 4 px | 31.2 | 0.636 | 0.244 | 0.338 |
| **U-Net-guided local sweeps, ±2 px** | 37.0 | 0.915 | 0.915 | **0.911** |
| uniform-grid local sweeps, every 6 px | 37.2 | 0.893 | 0.295 | 0.432 |
| U-Net-guided local sweeps, ±3 px | 47.0 | 0.948 | 0.935 | 0.938 |
| uniform-grid local sweeps, every 7 px | 52.4 | 0.865 | 0.533 | 0.640 |

The uniform-grid rows are the same sweeps and the same detector placed
around a square grid of points instead of the predicted lines, without
rays, each measuring at least as much of the plane as the guided row above
it. They isolate what the U-Net contributes.

Two further baselines from the same `table.csv`, which the paper does not
tabulate:

| method | measured (%) | precision | recall | F1@1 |
|---|---|---|---|---|
| coarse raster 51 × 51 + step detector | 26.0 | 0.880 | 0.810 | 0.819 |
| coarse raster 61 × 61 + step detector | 37.2 | 0.812 | 0.786 | 0.770 |
| coarse raster 69 × 69 + step detector | 47.6 | 0.807 | 0.810 | 0.781 |
| full scan + step detector | 100.0 | 0.946 | 0.969 | **0.953** |

Read these against the guided rows: the full scan still scores highest, at
roughly twice the cost of the ±3 px sweeps. A strip of ±0 px (sweeping only
the predicted pixels) measures 13.8 % and scores F1@1 = 0.701, below the
U-Net alone, so it is not used.

![F1@1 against the fraction of the plane measured: U-Net prediction, U-Net-guided local sweeps and uniform-grid local sweeps.](docs/figures/two_step_f1_vs_measured.png)

*F1@1 against measurement coverage, averaged over the 50 test devices. Blue:
Step 1. Red: U-Net-guided local sweeps of half-width w = 1, 2, 3 px (Step 2).
Grey: the same sweeps around a uniform grid of points spaced 4, 6 and 7 px
apart, without the U-Net.*

## Device model

![The constant-capacitance model of the simulated device: (a) the capacitor network, (b) the four capacitance matrices.](docs/figures/dqd_model_full_bigb_v2.png)

*The constant-capacitance model of the simulated device (Fig. 2 of the paper). **(a)** The capacitor network: two quantum dots QD₁ and QD₂, a sensor dot QD_s, and three gates. **(b)** The four capacitance matrices that define a device. A device is one uniform draw of the 14 free parameters listed below.*

Each simulated device is a double quantum dot (DQD) capacitively coupled to
a single charge sensor, modelled with the QArray simulator in the
constant-capacitance approximation: the device is a network of fixed
capacitors, and for a gate-voltage vector V_g the ground-state charge
configuration n = (n₁, n₂) is the integer occupation that minimises the
electrostatic energy of the network. The transition lines of the stability
diagram are where two charge configurations are degenerate.

Each of the three islands (two dots and the sensor) couples to each of the
three gates — nine branches — and the islands couple to one another through
c_d1d2, c_s1d1 and c_s1d2 — three more, twelve drawn in (a). The
self-capacitances c_d1d1 and c_d2d2 are not drawn, so a device is specified
by **14 capacitances**, collected into four matrices: C_dd (2 × 2,
symmetric, so c_d1d2 = c_d2d1), C_dg (2 × 3), C_sd (1 × 2) and C_sg
(1 × 3). Every entry is drawn independently and uniformly from its interval,
in QArray's dimensionless capacitance units:

| matrix | entry | interval |
|---|---|---|
| C_dd | c_d1d1 | 0.30 – 1.40 |
| C_dd | c_d2d2 | 0.30 – 1.40 |
| C_dd | c_d1d2 | 0.20 – 2.00 |
| C_dg | c_d1g1 | 0.80 – 6.00 |
| C_dg | c_d2g2 | 0.80 – 6.00 |
| C_dg | c_d1g2 | 0.05 – 0.60 |
| C_dg | c_d2g1 | 0.05 – 0.60 |
| C_dg | c_d1g3 | 0.01 – 0.10 |
| C_dg | c_d2g3 | 0.01 – 0.10 |
| C_sd | c_s1d1 | 0.02 – 0.15 |
| C_sd | c_s1d2 | 0.02 – 0.15 |
| C_sg | c_s1g1 | 0.02 – 0.10 |
| C_sg | c_s1g2 | 0.02 – 0.10 |
| C_sg | c_s1g3 | 0.10 – 1.00 |

No sampled device is filtered or rejected. Training and test devices are
drawn from the same intervals and are separated by device identity only.
The intervals are `DEFAULT_INTERVALS` in
`src/csdrecon/config/capacitance_config.py`; this table is that dictionary.

## Method

![The network: two input channels — the measured ray signal and the visited mask — through the U-Net to one probability per pixel.](docs/figures/unet_io.png)

*Two input channels on the 100 × 100 grid — the sensor value at
ray-visited pixels, and the binary visited mask — through a depth-3
U-Net (32 → 64 → 128, 256-channel bottleneck; 100² → 50² → 25² → 12²,
skip connections) to a sigmoid head returning P(transition line) per
pixel over the whole plane, measured or not.*

| | |
|---|---|
| **Simulator** | QArray, constant-capacitance model (above): 14 capacitances per device, drawn uniformly from the intervals in the table. The ground truth is the exact charge-state boundary from the simulator, not an edge-detected image. Noise-free (NoNoise, nothing added afterwards). 550 devices: 500 training (75 of them validation), 50 held out. |
| **Window** | a 2 × 2 mV window, shifted at random per device by up to 35 % of its width along each axis, so the transition lines do not appear at fixed positions in the frame. 100 × 100 px. |
| **Measurement** | `n_rays × n_points` samples along rays from one corner. Rays are oblique, so one ray crosses both families of honeycomb edges. |
| **Network input** | 2 channels: the sensor value where a ray passed, scaled to [0, 1] (see *How the input is normalized*), and a visited mask, so "measured and low" is distinguishable from "never measured". |
| **Network** | fully convolutional U-Net, depth 3 (32→64→128, bottleneck 256), sigmoid head → one probability per pixel; 1 949 409 trainable parameters, the same for every budget. One model is trained per budget, 50 epochs, keeping the epoch with the best validation F1@1. |
| **Loss** | BCEWithLogits with the positive class weighted by its rarity (capped at 8) + soft Dice. Adam 1e-3, batch 16. |
| **Step 2** | local sweeps of half-width ±w (w = 1, 2, 3 px) around the binarized U-Net output, acquired row by row; every swept pixel is tested by the 3-pixel step detector r_k = \|d_k − d_{k−1}\| / (\|d_{k−1}\| + s), along each gate direction in which both neighbours were measured. A pixel is kept if its step value exceeds the q-quantile of the step values of that device's tested pixels: the quantile level q is chosen on the validation devices for each half-width (q = 0.6 at ±1 and ±2 px, 0.7 at ±3 px) and applied unchanged to every test device, so the numerical threshold is computed per device from its own step values. |
| **Metric** | tolerant **F1@τ**: a predicted pixel counts when a true line pixel lies within τ, and vice versa. τ = 0…3 are all reported. |

## Limitations

- Training and evaluation use **noise-free** constant-capacitance
  simulations. Sensor noise, charge switching, drift and lines curved by
  finite tunnel coupling are absent; transfer to fabricated devices is
  untested.
- Step 2 is run on the **simulated** charge-sensor signal, not on a device.
- One voltage window (2 × 2 mV) and resolution (100 × 100 px) throughout.
- Each ray budget was trained once (four of them re-trained from another
  seed after they failed to converge). Run-to-run variation was examined for
  8 × 60 only.
