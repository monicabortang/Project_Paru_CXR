"""Analisis kesalahan model S1 pada set uji 'all' (tanpa GPU, dari preds_all.csv).

  python scripts/analisis_kesalahan.py --runs hasil_colab/runs --out results/analisis

Pada ambang yang dipakai proyek (spesifisitas 90% di validasi, tersimpan di metrics.json):
  - FPR per subkelas negatif (Normal vs No Lung Opacity / Not Normal)
  - sensitivitas per ukuran lesi (luas bbox / luas citra, tertil) dan jumlah lesi
  - AUC & sensitivitas per kelompok usia, jenis kelamin, posisi
Hasil = rata-rata ± std (ddof=1) antar seed -> tabel_kesalahan.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MODELS = {"efficientnet_b0": "EfficientNet-B0", "swin_tiny_patch4_window7_224": "Swin-T"}


def lesion_frac(row) -> float:
    boxes = json.loads(row.boxes) if isinstance(row.boxes, str) and row.boxes else []
    if not boxes:
        return np.nan
    m = np.zeros((int(row.orig_h), int(row.orig_w)), dtype=bool)
    for x, y, w, h in boxes:
        m[int(y):int(y + h), int(x):int(x + w)] = True
    return float(m.mean())


def groups(d: pd.DataFrame, cuts) -> dict[str, pd.DataFrame]:
    neg, pos = d[d.label == 0], d[d.label == 1]
    g = {f"negatif: {c}": neg[neg.class3 == c] for c in ["Normal", "No Lung Opacity / Not Normal"]}
    for lab, lo, hi in [("kecil", 0, cuts[0]), ("sedang", cuts[0], cuts[1]), ("besar", cuts[1], 1.01)]:
        g[f"lesi {lab} ({lo:.0%}-{min(hi, 1):.0%} citra)"] = pos[(pos.lesion >= lo) & (pos.lesion < hi)]
    g["1 lesi"] = pos[pos.n_lesi == 1]
    g[">=2 lesi"] = pos[pos.n_lesi >= 2]
    d = d.assign(age_bin=pd.cut(d.age, [0, 40, 60, 120], right=False, labels=["<40", "40-59", ">=60"]))
    for col, name in [("age_bin", "usia"), ("sex", "jenis kelamin"), ("view", "posisi")]:
        for k, sub in d.groupby(col, observed=True):
            g[f"{name} {k}"] = sub
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/analisis")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, cuts = [], None
    for model, mname in MODELS.items():
        for sd in sorted((runs / "S1_all" / model).glob("seed*")):
            thr = json.loads((sd / "metrics.json").read_text())["checkpoint"]["thr_spec"]
            d = pd.read_csv(sd / "preds_all.csv")
            d["lesion"] = d.apply(lesion_frac, axis=1)
            d["n_lesi"] = d.boxes.fillna("[]").map(lambda s: len(json.loads(s)) if s else 0)
            if cuts is None:  # tertil ukuran lesi, sama untuk semua run
                cuts = tuple(np.nanquantile(d.loc[d.label == 1, "lesion"], [1 / 3, 2 / 3]))
            for name, g in groups(d, cuts).items():
                yh = g.prob >= thr
                row = {"model": mname, "seed": sd.name, "kelompok": name, "n": len(g)}
                if g.label.nunique() == 2:
                    row["auc"] = roc_auc_score(g.label, g.prob)
                if (g.label == 1).any():
                    row["sens"] = yh[g.label == 1].mean()
                if (g.label == 0).any():
                    row["fpr"] = yh[g.label == 0].mean()
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out / "_kesalahan_per_seed.csv", index=False)

    def ms(s):
        s = s.dropna()
        return "" if s.empty else f"{s.mean():.3f} ± {s.std(ddof=1):.3f}"

    t = df.groupby(["model", "kelompok"], sort=False).agg(
        n=("n", "first"), auc=("auc", ms), sens=("sens", ms), fpr=("fpr", ms)).reset_index()
    t.to_csv(out / "tabel_kesalahan.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(t.to_string(index=False))
    print(f"\nTertil luas lesi: {cuts[0]:.3f}, {cuts[1]:.3f} | tersimpan: {out/'tabel_kesalahan.csv'}")


if __name__ == "__main__":
    main()
