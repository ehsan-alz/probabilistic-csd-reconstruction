"""
run_27_rescore_measured.py -- re-score the reported models with the signal
channel scaled by the measured ray pixels only.  No training.

    python scripts/run_27_rescore_measured.py
    python scripts/run_19_two_step.py      # then Step 2 (reads OUT)
    python scripts/run_23_equal_seeds.py   # and its baseline

The reported checkpoints and their stored thresholds are kept; test.npz and
train.npz (whose validation slice chooses q in Step 2) are rebuilt with
run_24.remeasure.  The scores come from evaluation.score(), unchanged.  First
the reported inputs are scored the same way and must reproduce the reported
comparison.csv; a mismatch stops the run.

OUT = results/<run>_rescored_measured/, laid out like the reported run folder,
which is only read.
"""
import csv
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np

import run_24_measured_norm as R24
from csdrecon.ml import grid_train
from csdrecon.ml.grid_metrics import evaluate
from csdrecon.study import evaluation
from run_7_virtual_gates import model_dir

OUT = R24.ORIG + "_rescored_measured"
KEYS = [k + "@1" for k in ("precision", "recall", "f1")] + ["f1@0"]


def raw_split(path):
    d = np.load(path, allow_pickle=True)
    return d["X"], d["Y"], [str(s) for s in d["samples"]]


def score(cell_dir, name, npz):
    ck = os.path.join(R24.ORIG, name, model_dir(R24.ORIG, name), "unet.pt")
    r, p = int(name.split("_")[0]), int(name.split("_rays_")[1].split("_")[0])
    return evaluation.score(SimpleNamespace(
        name=name, n_rays=r, n_points=p, sampling="rays", checkpoint=ck,
        test_npz=npz))[:2]


def val_curve(name, npz):
    """validation F1@1 at every candidate threshold (grid_train's slice)"""
    X, Y, _ = raw_split(npz)
    vi = np.random.default_rng(grid_train.SEED).permutation(len(Y))[
        :max(1, int(grid_train.VAL_FRACTION * len(Y)))]
    net, ck = grid_train.load(os.path.join(
        R24.ORIG, name, model_dir(R24.ORIG, name), "unet.pt"))
    prob = grid_train.predict(net, X[vi])
    return float(ck["threshold"]), {
        t: evaluate(prob > t, Y[vi], taus=(1,))["f1@1"]
        for t in (.3, .4, .5, .6, .7, .8, .9)}


def main():
    os.makedirs(OUT, exist_ok=True)
    shutil.copy2(os.path.join(R24.ORIG, "retrain_collapsed.json"), OUT)
    with open(os.path.join(R24.ORIG, "comparison.csv"), newline="") as f:
        old = list(csv.DictReader(f))
    strict, new, comp = evaluation.load_split, [], []
    for row in old:
        name = row["configuration"]
        src, dst = os.path.join(R24.ORIG, name), os.path.join(OUT, name)
        md = model_dir(R24.ORIG, name)
        ed = md.replace("model", "evaluation")
        os.makedirs(os.path.join(dst, ed), exist_ok=True)
        shutil.copytree(os.path.join(src, md), os.path.join(dst, md),
                        dirs_exist_ok=True)
        shutil.copy2(os.path.join(src, "config.json"), dst)
        for sp in ("test", "train"):
            R24.remeasure(os.path.join(src, sp + ".npz"),
                          os.path.join(dst, sp + ".npz"))
        evaluation.load_split = raw_split        # the reported inputs
        m0, r0 = score(src, name, os.path.join(src, "test.npz"))
        evaluation.load_split = strict           # refuses full-diagram splits
        m1, r1 = score(dst, name, os.path.join(dst, "test.npz"))
        for k in KEYS + ["coverage", "threshold"]:
            assert abs(m0[k] - float(row[k])) < 1e-3, (name, k, m0[k], row[k])
        assert [a["sample"] for a in r0] == [a["sample"] for a in r1]
        with open(os.path.join(dst, ed, "metrics.json"), "w") as f:
            json.dump(m1, f, indent=1)
        with open(os.path.join(dst, ed, "per_device.csv"), "w",
                  newline="") as f:
            w = csv.DictWriter(f, r1[0])
            w.writeheader()
            w.writerows(r1)
        new.append({k: m1.get(k, v) for k, v in row.items()})
        t, c0 = val_curve(name, os.path.join(src, "train.npz"))
        _, c1 = val_curve(name, os.path.join(dst, "train.npz"))
        d = np.array([b["f1@1"] - a["f1@1"] for a, b in zip(r0, r1)])
        comp.append({
            "configuration": name, "threshold": t,
            "threshold_rechosen": max(c1, key=c1.get),
            "val_reported": c0[t], "val_measured": c1[t],
            **{k + s: m[k] for k in KEYS
               for s, m in (("_reported", m0), ("_measured", m1))},
            "f1@1_table_reported": float(row["f1@1"]),
            "f1@1_diff": float(d.mean()),
            "f1@1_diff_sem": float(d.std(ddof=1) / len(d) ** .5),
            "worst_device": float(d.min()), "best_device": float(d.max())})
        c = comp[-1]
        print("%-30s F1@1 %.4f -> %.4f  thr %.1f (rechosen %.1f)  val %.4f "
              "-> %.4f" % (name, c["f1@1_reported"], c["f1@1_measured"], t,
                           c["threshold_rechosen"], c["val_reported"],
                           c["val_measured"]), flush=True)
    for path, rows in (("comparison.csv", new), ("reported_vs_measured.csv",
                                                 comp)):
        with open(os.path.join(OUT, path), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
