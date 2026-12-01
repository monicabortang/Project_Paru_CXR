"""Audit overfitting (dari history.csv) dan dampak kebocoran pasien (dari preds_all.csv).

  python scripts/audit_overfit_leak.py --runs hasil_colab/runs --out results/audit

Overfitting per run:
  best_ep      epoch dengan AUC validasi tertinggi (bobot yang disimpan)
  n_ep         jumlah epoch sampai berhenti
  vloss_min_ep epoch dengan loss validasi terendah
  gap_best     val_loss - train_loss pada best_ep (>0 besar = model lebih yakin di data latih)
  vloss_rise   kenaikan val_loss dari minimumnya sampai epoch terakhir
  auc_val / auc_test  AUC validasi terbaik vs AUC uji (domain yang sama)
Kebocoran: AUC uji semua vs tanpa citra tersangka, AUC pada tersangka saja, dan
p-value permutasi (seberapa sering 230 citra acak memberi AUC setinggi tersangka).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# domain uji yang sesuai dengan data latih tiap skenario
SAME_DOMAIN = {"S1": "all", "S2_AP_matched": "AP_matched", "S2_AP_natural": "AP_natural",
               "S3_PA_matched": "PA_matched", "S3_PA_natural": "PA_natural"}


def same_domain(scen: str) -> str:
    for k, v in SAME_DOMAIN.items():
        if scen.startswith(k):
            return v
    return "all"


def overfit_table(runs: Path) -> pd.DataFrame:
    rows = []
    for h in sorted(runs.glob("*/*/seed*/history.csv")):
        rd = h.parent
        scen, model, seed = rd.parts[-3], rd.parts[-2], rd.parts[-1]
        if "smoke" in scen:
            continue
        d = pd.read_csv(h)
        b = d.val_auc.idxmax()
        vmin = d.val_loss.idxmin()
        row = dict(run=scen, model=model, seed=seed, n_ep=len(d),
                   best_ep=int(d.epoch[b]), vloss_min_ep=int(d.epoch[vmin]),
                   train_loss_best=d.train_loss[b], val_loss_best=d.val_loss[b],
                   gap_best=d.val_loss[b] - d.train_loss[b],
                   train_loss_last=d.train_loss.iloc[-1],
                   vloss_rise=d.val_loss.iloc[-1] - d.val_loss[vmin],
                   auc_val=d.val_auc[b])
        mj = rd / "metrics.json"
        if mj.exists():
            m = json.loads(mj.read_text())
            t = m.get("tests", m).get(same_domain(scen), {})
            row["auc_test"] = t.get("auc") if isinstance(t, dict) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if "auc_test" in df:
        df["val_minus_test"] = df.auc_val - df.auc_test
    # tanda: val_loss naik jelas setelah minimum DAN train_loss terus turun
    df["flag_overfit"] = (df.vloss_rise > 0.05) & (df.train_loss_last < df.train_loss_best)
    return df


def leak_table(runs: Path, suspects: set[str], n_perm: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in sorted(runs.glob("*/*/seed*/preds_all.csv")):
        rd = p.parent
        if "smoke" in rd.parts[-3]:
            continue
        d = pd.read_csv(p)
        sus = d.patientId.isin(suspects).to_numpy()
        y, s = d.label.to_numpy(), d.prob.to_numpy()
        auc_all = roc_auc_score(y, s)
        auc_clean = roc_auc_score(y[~sus], s[~sus])
        auc_sus = roc_auc_score(y[sus], s[sus])
        # null: AUC pada subset acak berukuran sama dengan prevalensi sama
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        k1, k0 = int(y[sus].sum()), int((1 - y[sus]).sum())
        null = np.array([roc_auc_score(np.r_[np.ones(k1), np.zeros(k0)],
                                       np.r_[s[rng.choice(pos, k1, False)], s[rng.choice(neg, k0, False)]])
                         for _ in range(n_perm)])
        rows.append(dict(run=rd.parts[-3], model=rd.parts[-2], seed=rd.parts[-1],
                         n_sus=int(sus.sum()), auc_all=auc_all, auc_clean=auc_clean,
                         delta=auc_clean - auc_all, auc_suspects=auc_sus,
                         p_perm=float((null >= auc_sus).mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--suspects", default="splits/audit_leak_suspects.csv")
    ap.add_argument("--out", default="results/audit")
    ap.add_argument("--n_perm", type=int, default=1000)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    of = overfit_table(runs)
    of.to_csv(out / "overfit_per_run.csv", index=False)
    sus = set(pd.read_csv(a.suspects).patientId)
    lk = leak_table(runs, sus, a.n_perm, 0)
    lk.to_csv(out / "leak_sensitivity.csv", index=False)

    pd.set_option("display.width", 220)
    print(of.round(4).to_string(index=False))
    print()
    print(lk.round(4).to_string(index=False))
    print(f"\nTersimpan: {out/'overfit_per_run.csv'}, {out/'leak_sensitivity.csv'}")


if __name__ == "__main__":
    main()
