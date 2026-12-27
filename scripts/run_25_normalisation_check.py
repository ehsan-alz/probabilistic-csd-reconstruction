"""
run_25_normalisation_check.py -- 8 x 60: does the full-diagram scaling of the
reported runs matter?

    python scripts/run_25_normalisation_check.py train    # 2 arms x 4 seeds
    python scripts/run_25_normalisation_check.py report   # tables from them
    python scripts/run_25_normalisation_check.py step2 [names]   # local sweeps

Arms (same devices, masks, labels, validation slice, network, loss, Adam,
learning rate, batch, 50 epochs, no gradient clipping; run_24 has the detail):
  control   inputs of the reported run (scaled by the full diagram)
  measured  channel 0 scaled by the measured pixels of each device only
BOTH arms train ALL of seeds 0-3, so every seed has a partner and no run is
dropped.  The reported seed rule (first of 0, 1, 2, 3 with best validation
F1@1 >= 0.55) is applied afterwards, on validation scores only.

Nothing existing is overwritten; a finished attempt is not repeated.
Output: results/normalisation_check_8x60/
"""
import json
import os
import sys
import time

import numpy as np

import run_24_measured_norm as R24          # sets GRAD_CLIP = None
from csdrecon.ml import grid_metrics, grid_train

CELL = R24.cell_name(8, 60)
SRC = os.path.join(R24.ORIG, CELL)
OUT = os.path.join(R24.ROOT, "results", "normalisation_check_8x60")
ORIG_MODEL = os.path.join(SRC, "model_seed2", "unet.pt")
UNFINISHED = os.path.join(R24.ORIG + "_measnorm", CELL)
ARMS = ("control", "measured")


def data(arm, split):
    path = (os.path.join(SRC, split + ".npz") if arm == "control"
            else os.path.join(OUT, "measured_%s.npz" % split))
    if not os.path.exists(path):
        os.makedirs(OUT, exist_ok=True)
        R24.remeasure(os.path.join(SRC, split + ".npz"), path)
    d = np.load(path, allow_pickle=True)
    return d["X"], d["Y"]


def score(net, thr, X, Y):
    """mean scores, and F1@1 of every device"""
    e, P = R24.metrics(net, thr, X, Y)
    e = {k: float(v) for k, v in e.items() if np.isscalar(v)}
    e["f1@1_per_device"] = [
        float(grid_metrics.evaluate(P[i:i + 1], Y[i:i + 1] > 0.5)["f1@1"])
        for i in range(len(P))]
    return e


def train():
    for seed in R24.SEEDS:
        for arm in ARMS:
            d = os.path.join(OUT, arm, "seed%d" % seed)
            if os.path.exists(os.path.join(d, "attempt.json")):
                continue
            X, Y = data(arm, "train")
            t0 = time.time()
            net, thr, hist = grid_train.train(X, Y, epochs=R24.EPOCHS,
                                              verbose=False, seed=seed)
            grid_train.save(net, thr, os.path.join(d, "unet.pt"), 8, 60,
                            extra={"train_seed": seed, "grad_clip": None,
                                   "epochs": R24.EPOCHS, "arm": arm})
            a = {"arm": arm, "seed": seed, "threshold": float(thr),
                 "best_val_f1": max(hist["val_f1"]),
                 "best_epoch": int(np.argmax(hist["val_f1"])) + 1,
                 "minutes": (time.time() - t0) / 60, "history": hist,
                 "test": score(net, thr, *data(arm, "test"))}
            with open(os.path.join(d, "attempt.json"), "w") as fh:
                json.dump(a, fh, indent=1)
            print("%-8s seed %d  val %.4f (epoch %d, thr %.2f)  test F1@1 "
                  "%.4f  %.1f min" % (arm, seed, a["best_val_f1"],
                                      a["best_epoch"], thr,
                                      a["test"]["f1@1"], a["minutes"]),
                  flush=True)


def report():
    rows = {}
    net, ck = grid_train.load(ORIG_MODEL)
    thr = float(ck["threshold"])
    rows["baseline: reported model, full-diagram scaling"] = score(
        net, thr, *data("control", "test"))
    rows["inference only: reported model, measured scaling"] = score(
        net, thr, *data("measured", "test"))
    for s in (0, 1):
        p = os.path.join(UNFINISHED, "model_seed%d" % s, "unet.pt")
        if os.path.exists(p):
            net, ck = grid_train.load(p)
            rows["2026-12-22 unfinished run, measured, seed %d" % s] = score(
                net, float(ck["threshold"]), *data("measured", "test"))
    att = {}
    for arm in ARMS:
        for s in R24.SEEDS:
            p = os.path.join(OUT, arm, "seed%d" % s, "attempt.json")
            if os.path.exists(p):
                with open(p) as fh:
                    att[arm, s] = json.load(fh)
        ok = [s for s in R24.SEEDS if (arm, s) in att
              and att[arm, s]["best_val_f1"] >= R24.COLLAPSE_VAL_F1]
        print(arm, "-- seed chosen by the reported rule:", ok[:1] or None)
        if ok:
            rows["retrained: %s, seed %d (rule)" % (arm, ok[0])] = \
                att[arm, ok[0]]["test"]
    print("\nseed  arm       val F1@1  epoch  thr   test P    R      F1@0   "
          "F1@1")
    for (arm, s), a in sorted(att.items(), key=lambda t: (t[0][1], t[0][0])):
        t = a["test"]
        print("%d     %-8s  %.4f    %2d     %.2f  %.3f     %.3f  %.3f  %.4f"
              % (s, arm, a["best_val_f1"], a["best_epoch"], a["threshold"],
                 t["precision@1"], t["recall@1"], t["f1@0"], t["f1@1"]))
    base = np.array(rows["baseline: reported model, full-diagram scaling"]
                    ["f1@1_per_device"])
    print("\n%-52s %6s %6s %6s %6s %9s" % ("test, 50 devices", "P@1", "R@1",
                                          "F1@0", "F1@1", "dF1@1"))
    for k, t in rows.items():
        d = np.array(t["f1@1_per_device"]) - base
        t["paired_diff_mean"] = float(d.mean())
        t["paired_diff_sem"] = float(d.std(ddof=1) / np.sqrt(len(d)))
        print("%-52s %6.3f %6.3f %6.3f %6.4f %+.4f +- %.4f (sem)" % (
            k, t["precision@1"], t["recall@1"], t["f1@0"], t["f1@1"],
            t["paired_diff_mean"], t["paired_diff_sem"]))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def step2():
    """Step 2 (run_19: two_step, w = 1, 2, 3) behind each converged model; q
    chosen on the validation devices, as reported."""
    import run_19_two_step as R19
    for sp in ("train", "test"):      # run_19 reads <run>/<cell>/<split>.npz
        a = np.load(os.path.join(UNFINISHED, sp + ".npz"), allow_pickle=True)
        assert np.array_equal(a["X"], data("measured", sp)[0])
    runs = {"baseline": (R24.ORIG, ORIG_MODEL),
            "inference_only": (R24.ORIG + "_measnorm", ORIG_MODEL)}
    for arm in ARMS:
        for s in R24.SEEDS:
            d = os.path.join(OUT, arm, "seed%d" % s)
            p = os.path.join(d, "attempt.json")
            if os.path.exists(p):
                with open(p) as fh:
                    if json.load(fh)["best_val_f1"] < R24.COLLAPSE_VAL_F1:
                        continue
                runs["%s_seed%d" % (arm, s)] = (
                    R24.ORIG + ("_measnorm" if arm == "measured" else ""),
                    os.path.join(d, "unet.pt"))
    for name in sys.argv[2:] or runs:
        R19.RUN_DIR, model = runs[name]
        net, ck = grid_train.load(model)
        val, test = (R19.load(net, float(ck["threshold"]), sp)
                     for sp in ("validation", "test"))
        rows = []
        for w in (1, 2, 3):
            q = R19.choose(val, R19.two_step, w)
            rows.append({"w": w, "q": q, **R19.run(test, R19.two_step, q, w)})
            r = rows[-1]
            print("%-16s w=%d q=%.2f  measured %.1f%%  P %.3f  R %.3f  F1@1 "
                  "%.4f" % (name, w, q, r["measured"], r["precision"],
                            r["recall"], r["f1"]), flush=True)
        with open(os.path.join(OUT, "step2_%s.json" % name), "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    {"train": train, "report": report, "step2": step2}[sys.argv[1]]()
