"""Menjalankan grid eksperimen (latih + evaluasi), dapat dilanjutkan (resume).

Run yang sudah selesai (history.csv + metrics.json) akan dilewati, sehingga aman
dijalankan ulang di sesi Kaggle berikutnya (simpan folder runs/ sebagai output).

  python scripts/run_experiments.py --group core \
      --splits /kaggle/working/splits --img_root /kaggle/working/data \
      [--external kermany=/kaggle/working/external/kermany/kermany.csv]

Grup:
  baseline : S1_all x efficientnet_b0 x seed 0,1,2                         (3 run, Progress 3)
  main     : S1_all x swin_tiny_patch4_window7_224 x seed 0,1,2            (3 run, Progress 4)
  p5a      : S2/S3 matched x 2 model x seed 0,1,2                          (12 run, Progress 5)
  p5b      : S2/S3 natural x 2 model; ablasi CLAHE/pos_weight; LR 1e-4/1e-3 (8 run, Progress 5)
  core     : S1_all, S2_AP_matched, S3_PA_matched  x 2 model x seed 0,1,2  (18 run)
  natural  : S2_AP_natural, S3_PA_natural          x 2 model x seed 0      (4 run)
  s4       : S4_*_f1/f5/f10                        x 2 model x seed 0      (12 run)
  ablation : S1_all + CLAHE ; S1_all + pos_weight  x 2 model x seed 0      (4 run)
  ablation_swin : Swin-T S1_all + CLAHE / pos_weight / LR 3e-5 / LR 3e-4   (4 run, Progress 7)
  smoke    : uji cepat 1 epoch, 256 citra (cek pipeline sebelum run panjang)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MODELS = ["efficientnet_b0", "swin_tiny_patch4_window7_224"]

GROUPS = {
    "baseline": [("S1_all", "efficientnet_b0", sd, []) for sd in (0, 1, 2)],  # Progress 3
    "main": [("S1_all", "swin_tiny_patch4_window7_224", sd, []) for sd in (0, 1, 2)],  # Progress 4
    # Progress 5a: pergeseran posisi (matched) - inti penelitian
    "p5a": [(s_, m, sd, []) for s_ in ["S2_AP_matched", "S3_PA_matched"] for m in MODELS for sd in (0, 1, 2)],
    # Progress 5b: versi natural, ablasi (EfficientNet-B0), tuning learning rate
    "p5b": [(s_, m, 0, []) for s_ in ["S2_AP_natural", "S3_PA_natural"] for m in MODELS]
           + [("S1_all", "efficientnet_b0", 0, ["--clahe", "--tag", "_clahe"]),
              ("S1_all", "efficientnet_b0", 0, ["--pos_weight", "--tag", "_posw"]),
              ("S1_all", "efficientnet_b0", 0, ["--lr", "1e-4", "--tag", "_lr1e-4"]),
              ("S1_all", "efficientnet_b0", 0, ["--lr", "1e-3", "--tag", "_lr1e-3"])],
    "core": [(s, m, sd, []) for s in ["S1_all", "S2_AP_matched", "S3_PA_matched"]
             for m in MODELS for sd in (0, 1, 2)],
    "natural": [(s, m, 0, []) for s in ["S2_AP_natural", "S3_PA_natural"] for m in MODELS],
    "s4": [(f"S4_{d}_f{f}", m, 0, []) for d in ["AP2PA", "PA2AP"] for f in (1, 5, 10)
           for m in MODELS],
    "ablation": [("S1_all", m, 0, ["--clahe", "--tag", "_clahe"]) for m in MODELS]
                + [("S1_all", m, 0, ["--pos_weight", "--tag", "_posw"]) for m in MODELS],
    # Progress 7: ablasi & tuning LR untuk model utama (p5b hanya EfficientNet-B0)
    "ablation_swin": [("S1_all", MODELS[1], 0, ["--clahe", "--tag", "_clahe"]),
                      ("S1_all", MODELS[1], 0, ["--pos_weight", "--tag", "_posw"]),
                      ("S1_all", MODELS[1], 0, ["--lr", "3e-5", "--tag", "_lr3e-5"]),
                      ("S1_all", MODELS[1], 0, ["--lr", "3e-4", "--tag", "_lr3e-4"])],
    "smoke": [("S1_all", m, 0, ["--epochs", "1", "--max_train", "256", "--tag", "_smoke"])
              for m in MODELS],
}


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--splits", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--external", action="append", default=[])
    ap.add_argument("--workers", default="4")
    ap.add_argument("--models", default=None, help="batasi model, pisahkan koma")
    a = ap.parse_args()

    only = set(a.models.split(",")) if a.models else None
    for scen, model, seed, extra in GROUPS[a.group]:
        if only and model not in only:
            continue
        tag = extra[extra.index("--tag") + 1] if "--tag" in extra else ""
        rd = Path(a.runs) / f"{scen}{tag}" / model / f"seed{seed}"
        # history.csv baru ditulis setelah pelatihan selesai -> run yang terputus diulang
        if not (rd / "history.csv").exists():
            run([sys.executable, "-m", "src.train", "--splits", a.splits, "--scenario", scen,
                 "--img_root", a.img_root, "--model", model, "--seed", str(seed),
                 "--out", a.runs, "--workers", a.workers, *extra])
        if not (rd / "metrics.json").exists():
            ev = [sys.executable, "-m", "src.evaluate", "--run", str(rd), "--splits", a.splits,
                  "--img_root", a.img_root, "--workers", a.workers]
            for e in a.external:
                ev += ["--external", e]
            if a.group == "smoke":
                ev += ["--n_boot", "50", "--results_csv", "results/smoke_results.csv"]
            run(ev)
        else:
            print(f"[lewati] {rd} sudah selesai")


if __name__ == "__main__":
    main()
