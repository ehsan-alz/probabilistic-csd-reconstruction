"""
run_24_measured_norm.py -- retrain the 15-budget sweep with the signal
channel scaled by the MEASURED ray pixels only.

    python scripts/run_24_measured_norm.py 8x60            # one cell
    python scripts/run_24_measured_norm.py all             # all 15
    python scripts/run_24_measured_norm.py 8x60 --control  # original data

Why.  The train/test splits of the reported sweep
(results/4-5-6-7-8_rays_40-50-60_points_500_samples, built 2026-09-19) were
min-max scaled with the extrema of the full simulated diagram -- values an
experiment firing rays never measures.  Here channel 0 is rebuilt from the
raw simulated signal with ray_peaks.normalise_measured (the extrema of the
measured pixels of that device only), for the training, validation and test
devices alike.

Everything else is the original sweep, unchanged:
  - the same devices and device split (the samples listed in each original
    train.npz / test.npz), the same sampling mask (asserted identical),
    the same labels;
  - the same network, loss, optimizer, learning rate, batch size, 50 epochs,
    validation slice (15 % of the training devices, pinned to SEED) and
    epoch / threshold selection on the validation devices;
  - NO gradient clipping (GRAD_CLIP = None), as in the reported runs, which
    predate it;
  - the same seed protocol (run_10_retrain_collapsed.py): train seed 0; if
    its best validation F1@1 stays below 0.55, try seeds 1, 2, 3 in order and
    keep the first that reaches it.  Validation data only.

--control trains on the ORIGINAL (full-diagram) splits with the same code,
to separate the effect of the scaling from run-to-run variation.

The 15-budget sweep was not completed; the retraining check of the paper is
run_25 (8 x 60, four seeds per scaling).  run_27 uses remeasure() from here.

Nothing in the original run folder is touched.  Output:
results/4-5-6-7-8_rays_40-50-60_points_500_samples_measnorm/<cell>/
(or ..._control/ with --control).
"""
import json
import os
import sys
import time

import numpy as np

import _common  # noqa: F401  (import path + headless plotting)
from csdrecon.ml import grid_metrics, grid_train
from csdrecon.ml.ray_peaks import NORMALISATION, load_grid, normalise_measured

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG = os.path.join(ROOT, "results",
                    "4-5-6-7-8_rays_40-50-60_points_500_samples")
EPOCHS = 50
SEEDS = [0, 1, 2, 3]
COLLAPSE_VAL_F1 = 0.55
grid_train.GRAD_CLIP = None            # the reported runs had no clipping


def cell_name(rays, points):
    return "%d_rays_%d_points_500_samples" % (rays, points)


def local(sample):
    """sample folder of the original npz, on this machine"""
    s = str(sample)
    if os.path.isdir(s):
        return s
    tail = s.replace("\\", "/").split("data/")[-1]
    return os.path.join(ROOT, "data", tail)


def remeasure(npz_in, npz_out):
    """channel 0 from the raw signal, scaled by the measured pixels only"""
    d = np.load(npz_in, allow_pickle=True)
    X = d["X"].copy()
    for i, s in enumerate(d["samples"]):
        _ux, _uy, Z = load_grid(local(s))
        m = X[i, 1] > 0.5
        (v,) = normalise_measured(Z[m])
        X[i, 0] = 0.0
        X[i, 0][m] = v
        assert abs(v.min()) < 1e-6 and abs(v.max() - 1) < 1e-6 or \
            v.max() == v.min()
    np.savez_compressed(npz_out, X=X, Y=d["Y"], samples=d["samples"],
                        n_rays=d["n_rays"], n_points=d["n_points"],
                        sampling=d["sampling"], normalisation=NORMALISATION)
    return X, d["Y"]


def metrics(net, thr, X, Y):
    P = grid_train.predict(net, X) > thr
    e = grid_metrics.evaluate(P, Y > 0.5)
    e["coverage"] = float(X[:, 1].mean())
    e["threshold"] = float(thr)
    return e, P


def run_cell(rays, points, control):
    cell = cell_name(rays, points)
    out = os.path.join(ROOT, "results", os.path.basename(ORIG)
                       + ("_control" if control else "_measnorm"), cell)
    os.makedirs(out, exist_ok=True)
    if control:
        d = np.load(os.path.join(ORIG, cell, "train.npz"), allow_pickle=True)
        Xtr, Ytr = d["X"], d["Y"]
        d = np.load(os.path.join(ORIG, cell, "test.npz"), allow_pickle=True)
        Xte, Yte = d["X"], d["Y"]
    else:
        Xtr, Ytr = remeasure(os.path.join(ORIG, cell, "train.npz"),
                             os.path.join(out, "train.npz"))
        Xte, Yte = remeasure(os.path.join(ORIG, cell, "test.npz"),
                             os.path.join(out, "test.npz"))
    attempts, chosen = [], None
    for seed in SEEDS:
        t0 = time.time()
        net, thr, hist = grid_train.train(Xtr, Ytr, epochs=EPOCHS,
                                          verbose=False, seed=seed)
        minutes = (time.time() - t0) / 60
        best = max(hist["val_f1"])
        mdir = os.path.join(out, "model_seed%d" % seed)
        grid_train.save(net, thr, os.path.join(mdir, "unet.pt"), rays,
                        points, extra={"train_seed": seed, "epochs": EPOCHS,
                                       "grad_clip": None,
                                       "normalisation": "full_diagram_minmax"
                                       if control else NORMALISATION})
        with open(os.path.join(mdir, "history.json"), "w") as fh:
            json.dump(hist, fh)
        test, _ = metrics(net, thr, Xte, Yte)
        a = {"seed": seed, "best_val_f1": best, "threshold": float(thr),
             "best_epoch": int(np.argmax(hist["val_f1"])) + 1,
             "minutes": round(minutes, 2),
             "converged": best >= COLLAPSE_VAL_F1, "test": test}
        attempts.append(a)
        print("%s seed %d: val F1@1 %.4f (epoch %d, thr %.2f)  test F1@1 "
              "%.4f  %.1f min" % (cell, seed, best, a["best_epoch"], thr,
                                  test["f1@1"], minutes), flush=True)
        if a["converged"]:
            chosen = seed
            break
    rec = {"cell": cell, "control": control, "rule": "first of seeds %s "
           "with best val F1@1 >= %g (test devices play no part)"
           % (SEEDS, COLLAPSE_VAL_F1), "grad_clip": None,
           "attempts": attempts, "chosen_seed": chosen}
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(rec, fh, indent=2)
    return rec


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    control = "--control" in sys.argv
    if args == ["all"]:
        cells = [(r, p) for p in (40, 50, 60) for r in (4, 5, 6, 7, 8)]
    else:
        cells = [tuple(int(x) for x in a.split("x")) for a in args]
    for r, p in cells:
        run_cell(r, p, control)


if __name__ == "__main__":
    main()
