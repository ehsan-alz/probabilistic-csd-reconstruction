"""
run_26_normalisation_analysis.py -- the analysis that goes with run_25
(8 x 60, full-diagram against measured-point scaling).  Trains no model.

    python scripts/run_26_normalisation_analysis.py budgets   # inference
    python scripts/run_26_normalisation_analysis.py repro     # GPU, ~1 min
    python scripts/run_26_normalisation_analysis.py stats
    python scripts/run_26_normalisation_analysis.py figures

budgets  the 15 REPORTED models, unchanged, scored on the test devices with
         either scaling at the reported threshold
repro    is one training run repeatable?  same seed, same data, 2 epochs
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

import run_25_normalisation_check as R25
from csdrecon.ml import grid_train
from csdrecon.ml.ray_peaks import load_grid, normalise_measured

R24, OUT = R25.R24, R25.OUT


def reported_model(folder):
    """the checkpoint the paper uses: the retrained seed where there is one"""
    c = [d for d in os.listdir(folder) if d.startswith("model")
         and os.path.exists(os.path.join(folder, d, "training_summary.json"))]
    def val(d):
        with open(os.path.join(folder, d, "training_summary.json")) as fh:
            return json.load(fh)["best_val_f1"]
    return os.path.join(folder, max(c, key=val), "unet.pt")


def budgets():
    rows = []
    for p in (40, 50, 60):
        for r in (4, 5, 6, 7, 8):
            cell = os.path.join(R24.ORIG, R24.cell_name(r, p))
            d = np.load(os.path.join(cell, "test.npz"), allow_pickle=True)
            X0, Y = d["X"], d["Y"]
            X1, ratio = X0.copy(), []
            for i, s in enumerate(d["samples"]):
                Z = load_grid(R24.local(s))[2]
                m = X0[i, 1] > 0.5
                X1[i, 0] = 0
                X1[i, 0][m] = normalise_measured(Z[m])[0]
                ratio.append(np.ptp(Z[m]) / np.ptp(Z))
            net, ck = grid_train.load(reported_model(cell))
            a, b = (R25.score(net, float(ck["threshold"]), X, Y)
                    for X in (X0, X1))
            dd = np.array(b["f1@1_per_device"]) - a["f1@1_per_device"]
            rows.append({"budget": "%dx%d" % (r, p),
                         "coverage_pct": 100 * a["coverage"],
                         "devices_range_below_95pct":
                             int((np.array(ratio) < .95).sum()),
                         "f1_reported_scaling": a["f1@1"],
                         "f1_measured_scaling": b["f1@1"],
                         "diff": float(dd.mean()),
                         "diff_sem": float(dd.std(ddof=1) / len(dd) ** .5),
                         "worst_device": float(dd.min())})
            print("  ".join("%s=%s" % (k, v if isinstance(v, (str, int))
                                       else "%.4f" % v)
                            for k, v in rows[-1].items()), flush=True)
    with open(os.path.join(OUT, "budgets_inference_only.csv"), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


def repro():
    import torch
    X, Y = R25.data("control", "train")
    dev = grid_train.device()
    res = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if dev.type == "cuda"
           else None, "device": str(dev), "numpy": np.__version__,
           "python": sys.version.split()[0]}

    def md5(ts):
        return hashlib.md5(b"".join(t.detach().cpu().numpy().tobytes()
                                    for t in ts)).hexdigest()[:10]

    def first_step():
        """weights, batch order, loss and gradient of the first batch"""
        torch.manual_seed(0)
        net = grid_train.RayToLinesNet(in_channels=2).to(dev)
        w = md5(net.state_dict().values())
        order = torch.randperm(425, device=dev)
        sl = order[:16].cpu().numpy()
        x, y = torch.tensor(X[sl, :2]).to(dev), torch.tensor(Y[sl]).to(dev)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), y)
        loss.backward()
        return {"weights": w, "order": md5([order]), "loss": float(loss),
                "gradient": md5([p.grad for p in net.parameters()])}

    for mode in ("default (as in all runs)", "deterministic"):
        if mode == "deterministic":
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
        res[mode] = {"first_step": [first_step() for _ in range(3)],
                     "loss_2_epochs": [grid_train.train(
                         X, Y, epochs=2, verbose=False, seed=0)[2]
                         ["train_loss"] for _ in range(3)]}
    print(json.dumps(res, indent=1))
    with open(os.path.join(OUT, "reproducibility.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def repro_steps():
    """Where do two deterministic repeats part?  10 x 2 epochs, the Dice loss
    and the gradient norm of every step kept on the GPU until the end."""
    import torch
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    X, Y = R25.data("control", "train")
    dice, step, log = grid_train._soft_dice, torch.optim.Adam.step, []

    def dice2(a, b, *k):
        v = dice(a, b, *k)
        log.append(v.detach())
        return v

    def step2(self, *a, **k):
        g = [p.grad for q in self.param_groups for p in q["params"]]
        log.append(torch.stack([x.norm() for x in g]).norm())
        return step(self, *a, **k)
    grid_train._soft_dice, torch.optim.Adam.step = dice2, step2
    runs = []
    for _ in range(10):
        log.clear()
        h = grid_train.train(X, Y, epochs=2, verbose=False, seed=0)[2]
        runs.append((torch.stack(log).cpu().numpy(), h))
    out, first = [], runs[0][0]
    for k, (v, h) in enumerate(runs):
        d = np.flatnonzero(v != first)
        out.append({"run": k, "first_different_value": None if not len(d)
                    else {"step": int(d[0] // 2) + 1, "what":
                          ("loss", "gradient norm")[d[0] % 2]},
                    "largest_gradient_norm": float(v[1::2].max()),
                    "at_step": int(v[1::2].argmax()) + 1,
                    "train_loss": h["train_loss"], "val_f1": h["val_f1"]})
        print(out[-1], flush=True)
    with open(os.path.join(OUT, "reproducibility_steps.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def attempts():
    a = {}
    for arm in R25.ARMS:
        for s in R24.SEEDS:
            with open(os.path.join(OUT, arm, "seed%d" % s,
                                   "attempt.json")) as fh:
                a[arm, s] = json.load(fh)
    return a


def earlier():
    """runs made before run_25: the reported ones, and 2026-12-22's"""
    out = []
    for arm, base, names in (
            ("control", os.path.join(R24.ORIG, R25.CELL),
             {0: "model", 1: "model_seed1", 2: "model_seed2"}),
            ("measured", R25.UNFINISHED, {0: "model_seed0",
                                          1: "model_seed1"})):
        for s, n in names.items():
            with open(os.path.join(base, n, "history.json")) as fh:
                h = json.load(fh)
            net, ck = grid_train.load(os.path.join(base, n, "unet.pt"))
            t = R25.score(net, float(ck["threshold"]),
                          *R25.data(arm, "test"))
            out.append((arm, s, h, t))
    return out


KEYS = (("best_val_f1", "val F1@1"), ("f1@1", "test F1@1"),
        ("precision@1", "test P@1"), ("recall@1", "test R@1"),
        ("f1@0", "test F1@0"))


def stats():
    att, old = attempts(), earlier()
    ok = lambda v: v >= R24.COLLAPSE_VAL_F1                  # noqa: E731
    res = {"earlier_runs": [], "step1": {}, "step2": {}}
    print("earlier runs (not in the statistics below)")
    for arm, s, h, t in old:
        res["earlier_runs"].append({"arm": arm, "seed": s,
                                    "best_val_f1": max(h["val_f1"]),
                                    "test_f1@1": t["f1@1"]})
        print("  %-8s seed %d  val %.4f  test %.4f  %s" % (
            arm, s, max(h["val_f1"]), t["f1@1"],
            "converged" if ok(max(h["val_f1"])) else "COLLAPSED"))
    get = lambda a, k: a[k] if k in a else a["test"][k]      # noqa: E731
    for arm in R25.ARMS:
        runs = [att[arm, s] for s in R24.SEEDS]
        conv = [a for a in runs if ok(a["best_val_f1"])]
        n_old = [ok(max(h["val_f1"])) for x, _, h, _ in old if x == arm]
        print("\n%s: %d of %d converged (with the earlier runs %d of %d)"
              % (arm, len(conv), len(runs), len(conv) + sum(n_old),
                 len(runs) + len(n_old)))
        for a in runs:
            print("  seed %d %-9s" % (a["seed"], "converged" if a in conv
                                      else "COLLAPSED"),
                  "  ".join("%s %.4f" % (n, get(a, k)) for k, n in KEYS),
                  " thr %.2f epoch %d" % (a["threshold"], a["best_epoch"]))
        res["step1"][arm] = {"n": len(runs), "converged": len(conv)}
        for label, group in (("all", runs), ("converged", conv)):
            m = {k: [float(np.mean(v)), float(np.std(v, ddof=1))]
                 for k, _ in KEYS for v in [[get(a, k) for a in group]]}
            res["step1"][arm][label] = m
            print("  %-9s (n=%d) " % (label, len(group)),
                  "  ".join("%s %.4f +- %.4f" % (n, *m[k]) for k, n in KEYS))
    print("\nStep 2 (converged models)")
    for arm in R25.ARMS:
        rows = {}
        for s in R24.SEEDS:
            p = os.path.join(OUT, "step2_%s_seed%d.json" % (arm, s))
            if os.path.exists(p):
                with open(p) as fh:
                    rows[s] = json.load(fh)
        for i, w in enumerate((1, 2, 3)):
            m = {k: [float(np.mean(v)), float(np.std(v, ddof=1))]
                 for k in ("measured", "precision", "recall", "f1")
                 for v in [[r[i][k] for r in rows.values()]]}
            res["step2"]["%s_w%d" % (arm, w)] = m
            print("  %-8s w=%d (n=%d) " % (arm, w, len(rows)),
                  "  ".join("%s %.4f +- %.4f" % (k, *v)
                            for k, v in m.items()),
                  " F1 by seed", {s: round(r[i]["f1"], 4)
                                  for s, r in rows.items()},
                  "q", [r[i]["q"] for r in rows.values()])
    print("\nmeasured minus control")
    c, m = res["step1"]["control"], res["step1"]["measured"]
    diffs = [("Step 1 %s, %s" % (n, g), c[g][k], m[g][k])
             for g in ("all", "converged") for k, n in KEYS[:2]]
    diffs += [("Step 2 F1@1, w=%d" % w, res["step2"]["control_w%d" % w]["f1"],
               res["step2"]["measured_w%d" % w]["f1"]) for w in (1, 2, 3)]
    for n, a, b in diffs:
        res.setdefault("differences", {})[n] = [b[0] - a[0],
                                                100 * (b[0] / a[0] - 1)]
        print("  %-30s %+.4f  (%+.2f %%)" % (n, b[0] - a[0],
                                             100 * (b[0] / a[0] - 1)))
    with open(os.path.join(OUT, "statistics.json"), "w") as fh:
        json.dump(res, fh, indent=1)


NAMES = {"control": "full-diagram scaling",
         "measured": "measured-point scaling"}


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a86", "text.color": "#222",
                         "axes.labelcolor": "#222"})
    att, old = attempts(), earlier()
    ep = np.arange(1, R24.EPOCHS + 1)
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True,
                           sharey="row", layout="constrained")
    for j, arm in enumerate(R25.ARMS):
        col = ("#2a78d6", "#eb6834")[j]
        hs = [("seed %d" % s, att[arm, s]["history"], 1) for s in R24.SEEDS]
        hs += [("s%d" % s, h, 0) for x, s, h, _ in old if x == arm]
        for name, h, new in hs:
            good = max(h["val_f1"]) >= R24.COLLAPSE_VAL_F1
            for i, k in enumerate(("train_loss", "val_f1")):
                ax[i, j].plot(ep, h[k], color=col if new else "#9a9a96",
                              lw=1.4 if new else 0.9,
                              ls="-" if good else (0, (3, 1.5)))
            v = np.array(h["val_f1"])
            late = np.flatnonzero(v[15:] < R24.COLLAPSE_VAL_F1)
            if good and len(late):
                e = late[0] + 15
                ax[1, j].annotate("%s,\nepoch %d" % (name, e + 1),
                                  (e + 1, .66), xytext=(3, 0),
                                  textcoords="offset points", fontsize=6.5)
        ax[1, j].axhline(R24.COLLAPSE_VAL_F1, color="#222", lw=.6, ls=":")
        ax[1, j].text(30, R24.COLLAPSE_VAL_F1 + .01, "convergence rule 0.55",
                      ha="right", fontsize=6.5)
        ax[0, j].set_title(NAMES[arm], fontsize=9, loc="left")
        ax[1, j].set_xlabel("Epoch")
        ax[0, j].legend(handles=[
            plt.Line2D([], [], color=col, lw=1.4, label="this study"),
            plt.Line2D([], [], color="#9a9a96", lw=.9, label="earlier runs"),
            plt.Line2D([], [], color="#222", ls=(0, (3, 1.5)), lw=1,
                       label="dashed: never converged")],
            frameon=False, fontsize=6.5, loc="lower left")
    ax[0, 0].set_ylabel("Training loss")
    ax[1, 0].set_ylabel("Validation F1@1")
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "fig_training_curves." + e), dpi=250)
    plt.close(fig)

    # the same test devices for every model, picked from the reported model's
    # own scores (10th, 50th, 90th percentile), not from the new results
    rule = {arm: next(s for s in R24.SEEDS
                      if att[arm, s]["best_val_f1"] >= R24.COLLAPSE_VAL_F1)
            for arm in R25.ARMS}
    bad = [(a, s) for (a, s), v in att.items()
           if v["best_val_f1"] < R24.COLLAPSE_VAL_F1]
    P = lambda a, s: os.path.join(OUT, a, "seed%d" % s, "unet.pt")  # noqa
    cols = [("Reported model,\nfull-diagram", R25.ORIG_MODEL, "control"),
            ("Reported model,\nmeasured-point", R25.ORIG_MODEL, "measured")]
    cols += [("Retrained, seed %d,\n%s" % (rule[a], b), P(a, rule[a]), a)
             for a, b in (("control", "full-diagram"),
                          ("measured", "measured-point"))]
    cols += [("Collapsed run, seed %d,\n%s" % (
        s, NAMES[a].replace(" scaling", "")), P(a, s), a) for a, s in bad[:1]]
    pred, f1 = [], []
    for _, path, arm in cols:
        net, ck = grid_train.load(path)
        X, Y = R25.data(arm, "test")
        pred.append(grid_train.predict(net, X) > float(ck["threshold"]))
        f1.append(R25.score(net, float(ck["threshold"]), X, Y)
                  ["f1@1_per_device"])
    order = np.argsort(f1[0])
    pick = [order[4], order[24], order[44]]
    names = np.load(os.path.join(R25.SRC, "test.npz"),
                    allow_pickle=True)["samples"]
    n = len(cols) + 1
    fig, ax = plt.subplots(3, n, figsize=(1.32 * n, 4.7),
                           layout="constrained")
    for r, i in enumerate(pick):
        t = Y[i] > .5
        im = np.ones(t.shape + (3,))
        im[t] = .13
        im[X[i, 1] > .5] = np.where(t[X[i, 1] > .5][:, None], .13,
                                    np.array([.62, .77, .95]))
        ax[r, 0].imshow(im, origin="lower", interpolation="nearest")
        ax[r, 0].set_ylabel("%s\n(%s percentile)" % (
            str(names[i]).replace("\\", "/").split("/")[-1],
            ("10th", "50th", "90th")[r]))
        for c in range(len(cols)):
            p = pred[c][i]
            im = np.ones(t.shape + (3,))
            im[t & ~p] = [.72, .72, .70]
            im[p & ~t] = [.96, .66, .52]
            im[p & t] = [.13, .13, .13]
            ax[r, c + 1].imshow(im, origin="lower", interpolation="nearest")
            ax[r, c + 1].set_xlabel("F1@1 = %.3f" % f1[c][i], fontsize=7)
    for a, t in zip(ax[0], ["Truth and rays"] + [c[0] for c in cols]):
        a.set_title(t, fontsize=7)
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for c, l in (
        ("#212121", "true line, predicted"), ("#b8b8b3", "true line, missed"),
        ("#f5a885", "predicted, no line at that pixel"),
        ("#9ec4f2", "ray (first column)"))], loc="outside lower center",
        ncol=4, frameon=False, fontsize=7)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "fig_reconstructions." + e), dpi=250)
    print("devices:", [str(names[i])[-10:] for i in pick], "collapsed:", bad)


if __name__ == "__main__":
    if sys.argv[1].startswith("repro"):          # must be set before CUDA starts
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    globals()[sys.argv[1]]()
