"""Hitung ambang per posisi foto (AP/PA) dari data validasi, untuk aplikasi ParuScan.

Temuan penelitian: satu ambang global membuat sensitivitas pada foto PA rendah, karena ambang
terdorong oleh data AP yang prevalensinya lebih tinggi. Skrip ini menetapkan ambang terpisah
untuk AP dan PA pada spesifisitas yang sama (default 90%) memakai set validasi S1, lalu
menyimpannya ke <run>/thresholds.json yang otomatis dibaca aplikasi.

  python scripts/calibrate_view_thresholds.py --run model --splits splits --img_root data
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import threshold_at_specificity  # noqa: E402
from src.data import CXRDataset  # noqa: E402
from src.evaluate import load_run  # noqa: E402


def rates(y, p, thr):
    y, pred = np.asarray(y), np.asarray(p) >= thr
    sens = float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))
    spec = float((~pred & (y == 0)).sum() / max((y == 0).sum(), 1))
    return sens, spec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="model", help="folder berisi best.pt")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--img_root", default="data")
    ap.add_argument("--target_spec", type=float, default=0.90)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_run(Path(a.run), dev)
    scen = ck.get("scenario", "S1_all")
    df = pd.read_csv(Path(a.splits) / scen / "val.csv")
    ds = CXRDataset(df, a.img_root, ck["img_size"], train=False, clahe=bool(ck.get("clahe")))
    dl = DataLoader(ds, a.batch_size, num_workers=a.workers)
    probs = np.zeros(len(ds), np.float32)
    t0 = time.time()
    for k, (x, _, idx) in enumerate(dl):
        probs[idx.numpy()] = torch.sigmoid(model(x.to(dev)).squeeze(1)).float().cpu().numpy()
        if k % 10 == 0:
            print(f"  {min((k + 1) * a.batch_size, len(ds))}/{len(ds)} citra validasi", flush=True)
    df["prob"] = probs
    print(f"Inferensi selesai dalam {time.time() - t0:.0f} detik ({dev})")

    out = {"target_spec": a.target_spec, "scenario": scen, "model": ck["model"],
           "checkpoint_threshold": float(ck["thr_spec"]), "views": {}}
    print(f"\n{'subset':8s} {'n':>5s} {'ambang':>8s} {'sens':>6s} {'spec':>6s} | sens dgn ambang global")
    g = threshold_at_specificity(df.label, df.prob, a.target_spec)
    out["global"] = g
    for name, d in [("semua", df), ("AP", df[df.view == "AP"]), ("PA", df[df.view == "PA"])]:
        thr = g if name == "semua" else threshold_at_specificity(d.label, d.prob, a.target_spec)
        s, sp = rates(d.label, d.prob, thr)
        sg, _ = rates(d.label, d.prob, g)
        print(f"{name:8s} {len(d):5d} {thr:8.4f} {s:6.3f} {sp:6.3f} | {sg:.3f}")
        if name != "semua":
            out["views"][name] = {"threshold": thr, "n": int(len(d)), "n_pos": int(d.label.sum()),
                                  "sens": s, "spec": sp, "sens_global": sg}
    f = Path(a.run) / "thresholds.json"
    f.write_text(json.dumps(out, indent=2))
    print(f"\nTersimpan: {f}  (aplikasi otomatis memakainya saat posisi foto AP/PA dipilih)")


if __name__ == "__main__":
    main()
