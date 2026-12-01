"""Grad-CAM lintas posisi: apakah model yang dilatih di satu posisi melihat area yang
sama (lesi) atau beralih ke petunjuk lain (tepi citra, penanda teks) saat diuji di posisi lain?

Butuh GPU + data PNG (Colab). Run yang sudah punya ringkasan dilewati.
  python scripts/gradcam_lintas_posisi.py --runs runs --img_root /content/data
Hanya menyusun tabel dari JSON yang sudah ada (tanpa GPU):
  python scripts/gradcam_lintas_posisi.py --runs runs --skip_run

Keluaran: results/tables/tabel_gradcam_lintas_posisi.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCENARIOS = ["S1_all", "S2_AP_matched", "S3_PA_matched"]
MODELS = ["efficientnet_b0", "swin_tiny_patch4_window7_224"]
TESTS = ["AP_matched", "PA_matched"]
COLS = ["pointing_game", "energy_in_box", "iou@0.5", "border_energy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--img_root", default=None)
    ap.add_argument("--seed", default="seed0")
    ap.add_argument("--max_images", default="193")  # = semua positif di set uji matched
    ap.add_argument("--skip_run", action="store_true")
    ap.add_argument("--out", default="results/tables/tabel_gradcam_lintas_posisi.csv")
    a = ap.parse_args()
    runs = Path(a.runs)

    rows = []
    for scen in SCENARIOS:
        for model in MODELS:
            rd = runs / scen / model / a.seed
            for test in TESTS:
                summ = rd / f"gradcam_summary_{test}.json"
                if not summ.exists() and not a.skip_run:
                    if not (rd / "best.pt").exists() or a.img_root is None:
                        print(f"[lewati] {rd}: best.pt / --img_root tidak ada")
                        continue
                    subprocess.run([sys.executable, "-m", "src.gradcam", "--run", str(rd),
                                    "--test_csv", str(rd / f"preds_{test}.csv"),
                                    "--img_root", a.img_root, "--max_images", a.max_images],
                                   check=True)
                if not summ.exists():
                    continue
                s = json.loads(summ.read_text())
                base = s.get("baseline_acak", {})
                row = {"latih": scen, "model": model, "uji": test, "n_positif": s["n_positive"]}
                row |= {k: s["all_positive"][k] for k in COLS}
                row |= {f"acak_{k}": base.get(k) for k in ("energy_in_box", "border_energy")}
                rows.append(row)

    if not rows:
        print("Belum ada ringkasan Grad-CAM lintas posisi.")
        return
    df = pd.DataFrame(rows)
    # domain sendiri vs domain lain untuk model yang sama
    df["domain"] = [("sendiri" if (sc.startswith("S2") and t.startswith("AP")) or
                     (sc.startswith("S3") and t.startswith("PA")) else
                     "campuran" if sc == "S1_all" else "lain")
                    for sc, t in zip(df.latih, df.uji)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(a.out, index=False)
    with pd.option_context("display.width", 200):
        print(df.round(3).to_string(index=False))
    print(f"\nTersimpan: {a.out}")


if __name__ == "__main__":
    main()
