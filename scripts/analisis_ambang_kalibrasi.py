"""Analisis tambahan tanpa GPU (dari CSV prediksi): ambang skrining, kalibrasi, ambang Kermany.

  python scripts/analisis_ambang_kalibrasi.py --runs hasil_colab/runs --out results/analisis

1. Ambang (dipilih di VALIDASI, diuji di set uji):
     spec90      ambang proyek saat ini (spesifisitas 90%)
     sens90      sensitivitas 90% -> cocok untuk skrining dini
     youden      maksimum sens + spes - 1
     *_perview   ambang terpisah untuk AP dan PA (posisi diketahui dari DICOM)
2. Kalibrasi: Brier score, ECE (15 bin), NLL; sebelum dan sesudah temperature scaling
   (T dipasang di validasi). Diagram reliabilitas untuk seed 0.
3. Kermany: ambang RSNA vs ambang yang dikalibrasi ulang dengan sebagian kecil
   data Kermany (5/10/20%, diulang 200x, dievaluasi pada sisanya).
Semua ringkasan = rata-rata ± std (ddof=1) antar 3 seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

MODELS = {"efficientnet_b0": "EfficientNet-B0", "swin_tiny_patch4_window7_224": "Swin-T"}
TESTS = ["all", "AP_natural", "PA_natural"]
EPS = 1e-6


# ---------------------------------------------------------------- ambang
def thr_spec(y, p, spec=0.90):
    neg = np.sort(p[y == 0])
    k = min(max(int(np.ceil(spec * len(neg))) - 1, 0), len(neg) - 1)
    return float(np.nextafter(neg[k], np.inf))


def thr_sens(y, p, sens=0.90):
    """Ambang TERBESAR yang masih memberi sensitivitas >= target."""
    pos = np.sort(p[y == 1])[::-1]
    k = min(max(int(np.ceil(sens * len(pos))) - 1, 0), len(pos) - 1)
    return float(pos[k])


def thr_youden(y, p):
    fpr, tpr, t = roc_curve(y, p)
    return float(min(t[np.argmax(tpr - fpr)], 1.0))


RULES = {"spec90": thr_spec, "sens90": thr_sens, "youden": thr_youden}


def at_thr(y, p, t):
    yh = p >= t
    tp, fn = int((yh & (y == 1)).sum()), int((~yh & (y == 1)).sum())
    tn, fp = int((~yh & (y == 0)).sum()), int((yh & (y == 0)).sum())
    return {"sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
            "terlewat_per_1000_positif": 1000 * fn / max(tp + fn, 1)}


def apply_rule(rule, val, test):
    """val/test: DataFrame label, prob, view. Kembalikan metrik pada test."""
    y, p = test.label.to_numpy(int), test.prob.to_numpy()
    if not rule.endswith("_perview"):
        return at_thr(y, p, RULES[rule](val.label.to_numpy(int), val.prob.to_numpy()))
    base = RULES[rule.replace("_perview", "")]
    yhat_thr = np.empty(len(test))
    for v in ["AP", "PA"]:
        vv = val[val.view == v]
        yhat_thr[(test.view == v).to_numpy()] = base(vv.label.to_numpy(int), vv.prob.to_numpy())
    yh = p >= yhat_thr
    tp, fn = int((yh & (y == 1)).sum()), int((~yh & (y == 1)).sum())
    tn, fp = int((~yh & (y == 0)).sum()), int((yh & (y == 0)).sum())
    return {"sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
            "terlewat_per_1000_positif": 1000 * fn / max(tp + fn, 1)}


# ---------------------------------------------------------------- kalibrasi
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_temperature(y, p):
    z = logit(p)

    def nll(t):
        q = np.clip(1 / (1 + np.exp(-z / t)), EPS, 1 - EPS)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def scale(p, t):
    return 1 / (1 + np.exp(-logit(p) / t))


def calib(y, p, n_bins=15):
    q = np.clip(p, EPS, 1 - EPS)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(ece),
            "nll": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))}


def reliability(ax, y, p, label, n_bins=10):
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    xs = [p[bins == b].mean() for b in range(n_bins) if (bins == b).sum() >= 10]
    ys = [y[bins == b].mean() for b in range(n_bins) if (bins == b).sum() >= 10]
    ax.plot(xs, ys, marker="o", label=label)


# ---------------------------------------------------------------- utilitas
def ms(s):
    s = pd.Series(s, dtype=float)
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def load(run_dir: Path, splits: Path):
    val = pd.read_csv(run_dir / "val_preds.csv")
    meta = pd.read_csv(splits / "S1_all" / "val.csv")[["patientId", "view", "class3"]]
    val = val.merge(meta, on="patientId")
    tests = {t: pd.read_csv(run_dir / f"preds_{t}.csv") for t in TESTS + ["kermany"]
             if (run_dir / f"preds_{t}.csv").exists()}
    return val, tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="results/analisis")
    ap.add_argument("--n_rep", type=int, default=200)
    a = ap.parse_args()
    runs, splits, out = Path(a.runs), Path(a.splits), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    thr_rows, cal_rows, ker_rows = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for mi, (model, mname) in enumerate(MODELS.items()):
        for seed_dir in sorted((runs / "S1_all" / model).glob("seed*")):
            seed = seed_dir.name
            val, tests = load(seed_dir, splits)

            # 1. ambang
            for test in TESTS:
                for rule in ["spec90", "sens90", "youden", "spec90_perview", "sens90_perview"]:
                    thr_rows.append({"model": mname, "seed": seed, "uji": test, "aturan": rule}
                                    | apply_rule(rule, val, tests[test]))

            # 2. kalibrasi
            t = fit_temperature(val.label.to_numpy(), val.prob.to_numpy())
            for test in ["all", "kermany"]:
                d = tests.get(test)
                if d is None:
                    continue
                y, p = d.label.to_numpy(float), d.prob.to_numpy()
                cal_rows.append({"model": mname, "seed": seed, "uji": test, "versi": "asli",
                                 "T": 1.0} | calib(y, p))
                cal_rows.append({"model": mname, "seed": seed, "uji": test, "versi": "temp_scaled",
                                 "T": t} | calib(y, scale(p, t)))
            if seed == "seed0":
                d = tests["all"]
                y, p = d.label.to_numpy(float), d.prob.to_numpy()
                ax = axes[mi]
                ax.plot([0, 1], [0, 1], "k--", lw=1, label="kalibrasi sempurna")
                reliability(ax, y, p, "asli")
                reliability(ax, y, scale(p, t), f"temperature scaling (T={t:.2f})")
                ax.set_title(f"{mname} (S1, seed 0, uji all)")
                ax.set_xlabel("probabilitas prediksi")
                ax.set_ylabel("proporsi positif sebenarnya")
                ax.legend(fontsize=8)

            # 3. Kermany: ambang RSNA vs dikalibrasi ulang dengan sebagian data Kermany
            k = tests.get("kermany")
            if k is None:
                continue
            y, p = k.label.to_numpy(int), k.prob.to_numpy()
            r = thr_spec(val.label.to_numpy(int), val.prob.to_numpy())
            ker_rows.append({"model": mname, "seed": seed, "data_kalibrasi": "0% (ambang RSNA)",
                             "auc": roc_auc_score(y, p)} | at_thr(y, p, r))
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            for frac in [0.05, 0.10, 0.20]:
                reps = []
                for _ in range(a.n_rep):
                    cp = rng.choice(pos, max(2, round(frac * len(pos))), replace=False)
                    cn = rng.choice(neg, max(2, round(frac * len(neg))), replace=False)
                    cal = np.r_[cp, cn]
                    rest = np.setdiff1d(np.arange(len(y)), cal)
                    reps.append(at_thr(y[rest], p[rest], thr_youden(y[cal], p[cal])))
                rep = pd.DataFrame(reps).mean().to_dict()
                ker_rows.append({"model": mname, "seed": seed,
                                 "data_kalibrasi": f"{int(frac*100)}% Kermany "
                                                   f"(n={max(2, round(frac*len(pos))) + max(2, round(frac*len(neg)))})",
                                 "auc": roc_auc_score(y, p)} | rep)
    fig.tight_layout()
    fig.savefig(out / "diagram_reliabilitas.png", dpi=150)

    # ---- ringkas: mean ± std antar seed
    def summarize(rows, keys, cols):
        df = pd.DataFrame(rows)
        df.to_csv(out / f"_{keys[-1]}_per_seed.csv", index=False)
        return df.groupby(keys, sort=False)[cols].agg(ms).reset_index()

    t1 = summarize(thr_rows, ["model", "uji", "aturan"],
                   ["sens", "spec", "ppv", "npv", "terlewat_per_1000_positif"])
    t2 = summarize(cal_rows, ["model", "uji", "versi"], ["T", "brier", "ece", "nll"])
    t3 = summarize(ker_rows, ["model", "data_kalibrasi"], ["auc", "sens", "spec", "ppv", "npv"])
    t1.to_csv(out / "tabel_ambang.csv", index=False)
    t2.to_csv(out / "tabel_kalibrasi.csv", index=False)
    t3.to_csv(out / "tabel_kermany_ambang.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        for name, t in [("AMBANG", t1), ("KALIBRASI", t2), ("KERMANY", t3)]:
            print(f"\n=== {name} ===\n{t.to_string(index=False)}")
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
