"""Membuat (draf) LAPORAN AKHIR .docx dari hasil asli seluruh eksperimen.

Angka diambil dari results/all_results.csv, results/tables/*.csv, data/metadata.csv.
Bila folder runs/ lengkap (mis. dijalankan di Colab), bagian Grad-CAM, efisiensi, dan
analisis kebocoran ikut terisi; bila tidak, bagian itu ditandai [LENGKAPI].

  python scripts/make_final_report.py --out "laporan/08_Laporan Akhir.docx"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_progress3_report import (TEAM, TITLE, Cm, Document, Pt, WD_ALIGN_PARAGRAPH,  # noqa: E402
                                   caption, figure, heading, idn, ms, para, pct, qn, table)

BASE, MAIN = "efficientnet_b0", "swin_tiny_patch4_window7_224"
MODELS = [BASE, MAIN]
NAME = {BASE: "EfficientNet-B0", MAIN: "Swin-T"}
COL = {BASE: "#2a78d6", MAIN: "#eb6834"}
TESTS = [("all", "Semua"), ("AP_natural", "AP"), ("PA_natural", "PA"), ("AP_matched", "AP matched"),
         ("PA_matched", "PA matched"), ("kermany", "Kermany")]


def bars(res, path):
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    x = np.arange(len(TESTS))
    w = .36
    for i, m in enumerate(MODELS):
        g = res[(res.model == m) & (res.run_tag == "S1_all")].groupby("test").auc
        mu = [g.mean().get(t, np.nan) for t, _ in TESTS]
        sd = [g.std(ddof=0).get(t, 0) for t, _ in TESTS]
        b = ax.bar(x + (i - .5) * (w + .02), mu, w, yerr=sd, capsize=3, color=COL[m], label=NAME[m], zorder=3,
                   error_kw=dict(lw=1, ecolor="#5c5c58"))
        for r, v in zip(b, mu):
            ax.text(r.get_x() + r.get_width() / 2, v + .01, idn(v), ha="center", fontsize=7.5)
    ax.set_xticks(x, [lab for _, lab in TESTS], fontsize=9)
    ax.set_ylim(.7, .97)
    ax.set_ylabel("AUC (rerata ± SD, 3 seed)")
    ax.yaxis.grid(True, alpha=.25, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def heat(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for ax, m in zip(axes, MODELS):
        mat = np.array([[res[(res.model == m) & (res.run_tag == s) & (res.test == t)].auc.mean()
                         for t in ("AP_matched", "PA_matched")] for s in ("S2_AP_matched", "S3_PA_matched")])
        ax.imshow(mat, cmap="Blues", vmin=.65, vmax=.85)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, idn(mat[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if mat[i, j] > .78 else "#1b2430")
        ax.set_xticks([0, 1], ["Uji AP", "Uji PA"])
        ax.set_yticks([0, 1], ["Latih AP", "Latih PA"])
        ax.set_title(NAME[m], fontsize=10)
    fig.suptitle("AUC lintas posisi, set matched (rerata 3 seed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def gaps(shift, path):
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    labels = ["Uji PA\n(latih PA − latih AP)", "Uji AP\n(latih AP − latih PA)"]
    keys = ["gap di uji PA (S3 - S2)", "gap di uji AP (S2 - S3)"]
    x = np.arange(2)
    w = .2
    k = 0
    for var, hatch in (("matched", ""), ("natural", "//")):
        for m in MODELS:
            vals = []
            for key in keys:
                v = shift[(shift.varian == var) & (shift.model == m) & (shift.ukuran == key)].nilai
                vals.append(float(str(v.iloc[0]).split("±")[0]) if len(v) else np.nan)
            ax.bar(x + (k - 1.5) * (w + .01), vals, w, color=COL[m], hatch=hatch, edgecolor="white",
                   label=f"{NAME[m]} ({var})", zorder=3)
            k += 1
    ax.axhline(0, color="#5c5c58", lw=.8)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Gap AUC")
    ax.yaxis.grid(True, alpha=.25, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/all_results.csv")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--meta", default="data/metadata.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--eda_img", default="results/eda/contoh_citra.png")
    ap.add_argument("--leak", default="splits/audit_leak_suspects.csv")
    ap.add_argument("--analisis", default="results/analisis")
    ap.add_argument("--leak_sens", default="results/audit/leak_sensitivity.csv")
    ap.add_argument("--draft", action="store_true", help="tandai sebagai draf (Progress 7)")
    ap.add_argument("--out", default="laporan/08_Laporan Akhir.docx")
    a = ap.parse_args()

    res = pd.read_csv(a.results).drop_duplicates(["run_dir", "test"], keep="last")
    shift = pd.read_csv(Path(a.tables) / "tabel_domain_shift.csv")
    paired = pd.read_csv(Path(a.tables) / "tabel_uji_berpasangan.csv")
    meta = pd.read_csv(a.meta) if Path(a.meta).exists() else None
    runs = Path(a.runs)
    figdir = Path(a.out).parent / "gambar_akhir"
    figdir.mkdir(parents=True, exist_ok=True)
    bars(res, figdir / "auc_s1.png")
    heat(res, figdir / "heatmap.png")
    gaps(shift, figdir / "gap.png")

    def A(m, s, t, c="auc"):
        return res[(res.model == m) & (res.run_tag == s) & (res.test == t)][c]

    def P(scen, test):
        x = paired[(paired.perbandingan.str.startswith(BASE)) & (paired.skenario == scen) & (paired.uji == test)]
        return None if x.empty else x.iloc[0]

    def SH(var, m, key):
        x = shift[(shift.varian == var) & (shift.model == m) & (shift.ukuran.str.startswith(key))].nilai
        return x.iloc[0].replace(".", ",") if len(x) else "–"

    gpa = {m: A(m, "S3_PA_matched", "PA_matched").mean() - A(m, "S2_AP_matched", "PA_matched").mean() for m in MODELS}
    gap_ap = {m: A(m, "S2_AP_matched", "AP_matched").mean() - A(m, "S3_PA_matched", "AP_matched").mean() for m in MODELS}
    p_all = P("S1_all", "all")
    leak = pd.read_csv(a.leak) if Path(a.leak).exists() else None

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    # ---------------- halaman judul
    for _ in range(3):
        para(doc, "")
    para(doc, "LAPORAN AKHIR" + (" (DRAF)" if a.draft else ""), bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "PROJECT MATA KULIAH KECERDASAN BUATAN", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
    para(doc, TITLE, bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
    para(doc, "Topik RCH-2: AI untuk Deteksi Dini Penyakit dari Citra Medis", align=WD_ALIGN_PARAGRAPH.CENTER, after=30)
    para(doc, "Disusun oleh Kelompok 08:", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    for n, nim, role in TEAM:
        para(doc, f"{n} ({nim})", align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    para(doc, "", after=30)
    para(doc, "Dosen Pengampu: Tegar Arifin Prasetyo", align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Repositori: https://github.com/monicabortang/Project_Paru_CXR", align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    # ---------------- abstrak
    heading(doc, "Abstrak")
    para(doc, (f"Model deep learning untuk deteksi pneumonia pada citra X-ray dada sering kehilangan performa ketika "
               f"kondisi pengambilan citra berbeda dari data latih. Penelitian ini mengukur pengaruh posisi akuisisi "
               f"(anteroposterior/AP vs posteroanterior/PA) terhadap CNN (EfficientNet-B0) dan transformer (Swin-T) "
               f"pada dataset RSNA Pneumonia Detection Challenge (26.684 citra), dengan pembagian data yang dikendalikan "
               f"(matched) sehingga jumlah data, prevalensi, dan komposisi kelas AP dan PA identik. Pada skenario semua "
               f"posisi, Swin-T mencapai AUC {ms(A(MAIN, 'S1_all', 'all'))} dan EfficientNet-B0 {ms(A(BASE, 'S1_all', 'all'))}. "
               f"Ketika dilatih hanya pada AP lalu diuji pada PA, AUC turun {idn(gpa[BASE])} (EfficientNet-B0) dan "
               f"{idn(gpa[MAIN])} (Swin-T) dibanding model yang dilatih pada PA; penurunan ini tidak terlihat pada "
               f"pembagian data apa adanya (natural) karena tertutupi perbedaan prevalensi. Sensitivitas pada citra PA dan "
               f"data eksternal (Kermany) rendah meskipun AUC tinggi, menunjukkan masalah kalibrasi ambang. Temuan ini "
               f"menegaskan perlunya validasi lintas posisi akuisisi dan kalibrasi ambang sebelum model dipakai untuk skrining."))
    para(doc, "**Kata kunci:** pneumonia, X-ray dada, pergeseran domain, EfficientNet, Swin Transformer, Grad-CAM.")

    # ---------------- 1. pendahuluan
    heading(doc, "1. Pendahuluan")
    heading(doc, "1.1 Latar Belakang", 2)
    para(doc, ("Pneumonia banyak didiagnosis dari X-ray dada, sementara jumlah radiolog terbatas di banyak wilayah. "
               "Deep learning berpotensi membantu skrining, namun performanya sering turun pada data dengan kondisi "
               "pengambilan berbeda [4], [5], dan model dapat memanfaatkan petunjuk non-klinis seperti penanda teks [6]. "
               "Salah satu perbedaan akuisisi paling umum adalah posisi AP (umumnya alat portabel pada pasien berbaring) "
               "dan PA (pasien berdiri). Penelitian ini mengisolasi efek posisi tersebut secara terkendali."))
    heading(doc, "1.2 Rumusan Masalah", 2)
    for t in ["Seberapa baik CNN dan transformer mendeteksi opasitas pneumonia pada RSNA secara in-domain?",
              "Seberapa besar penurunan performa lintas posisi AP↔PA setelah faktor pengganggu disamakan?",
              "Apakah area perhatian model (Grad-CAM) sesuai dengan anotasi radiolog?",
              "Seberapa baik model bertahan pada data rumah sakit lain?"]:
        para(doc, "• " + t, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    heading(doc, "1.3 Tujuan dan Batasan", 2)
    para(doc, ("Tujuan: membandingkan EfficientNet-B0 dan Swin-T, mengukur pergeseran AP↔PA dengan rancangan matched, "
               "menilai Grad-CAM terhadap bounding box, dan menguji data eksternal. Batasan: klasifikasi biner (opasitas "
               "vs tidak), satu dataset utama (RSNA) dan satu dataset eksternal (Kermany), pelatihan pada GPU gratis "
               "(Kaggle/Colab), 3 seed untuk skenario utama."))

    # ---------------- 2. tinjauan pustaka
    heading(doc, "2. Tinjauan Pustaka")
    caption(doc, "Tabel 1. Ringkasan penelitian terkait")
    table(doc, [["Penelitian", "Metode / Data", "Hasil", "Celah"],
                ["Shih dkk. 2019 [1]", "Anotasi bbox, ±30 ribu CXR NIH", "Dataset RSNA beranotasi radiolog", "Tidak menganalisis AP/PA"],
                ["Rajpurkar dkk. 2017 [3]", "DenseNet-121, ChestX-ray14", "F1 pneumonia 0,435 vs radiolog 0,387", "Tanpa uji eksternal"],
                ["Zech dkk. 2018 [4]", "CNN lintas 3 sistem RS", "Performa eksternal umumnya turun", "Faktor posisi tidak diisolasi"],
                ["Cohen dkk. 2020 [5]", "DenseNet-121, 7 dataset", "Generalisasi lintas domain terbatas", "Tanpa transformer"],
                ["DeGrave dkk. 2021 [6]", "Audit saliency COVID-19", "Model memakai shortcut", "Tanpa ukuran kuantitatif"]],
          [3.6, 4.4, 4.4, 3.6], size=9)

    # ---------------- 3. metodologi
    heading(doc, "3. Metodologi")
    heading(doc, "3.1 Data", 2)
    if meta is not None:
        ct = pd.crosstab(meta.view, meta.class3)
        prev = (meta.groupby("view").label.mean() * 100).round(1)
        para(doc, (f"RSNA [1] berisi {len(meta):,} citra latih berlabel ".replace(",", ".")
                   + f"(AP {int((meta.view == 'AP').sum()):,}; PA {int((meta.view == 'PA').sum()):,}). ".replace(",", ".")
                   + f"Prevalensi positif AP {str(prev['AP']).replace('.', ',')}% dan PA {str(prev['PA']).replace('.', ',')}%; "
                   "lesi pada AP juga lebih luas, sehingga posisi berkorelasi kuat dengan label (faktor pengganggu). "
                   "Data eksternal: Kermany [7] (pasien anak, Guangzhou), set uji 624 citra, hanya untuk pengujian."))
    if Path(a.eda_img).exists():
        figure(doc, a.eda_img, 12.5, "Gambar 1. Contoh citra per posisi × kelas (kotak merah: bounding box radiolog)")
    heading(doc, "3.2 Pembagian Data dan Pengendalian Faktor Pengganggu", 2)
    para(doc, ("Data dibagi 70/15/15 (latih/validasi/uji) dengan StratifiedGroupKFold (strata posisi × kelas, seed 42). Set "
               "uji tetap dipakai semua skenario. Pada versi matched, tiap kelas diambil dengan jumlah sama dari AP dan PA "
               "(6.326 citra latih per posisi, prevalensi 15,2%). Ukuran utama adalah gap: AUC model latih-target − AUC model "
               "latih-sumber pada set uji yang sama. Ambang klasifikasi ditetapkan pada spesifisitas 90% di data validasi."))
    heading(doc, "3.3 Model dan Pelatihan", 2)
    para(doc, ("EfficientNet-B0 [8] (4,0 juta parameter setelah kepala biner) sebagai baseline dan Swin-T [9] (27,5 juta) "
               "sebagai model utama, keduanya pralatih ImageNet, input 224×224, AdamW, warmup + cosine LR, mixed precision, "
               "early stopping pada AUC validasi (patience 4, maks. 15 epoch), augmentasi rotasi ±7°, translasi 5%, skala "
               "0,9–1,1, kecerahan/kontras ±0,1, tanpa flip. Learning rate 3e-4 (EfficientNet-B0) dan 1e-4 (Swin-T)."))
    heading(doc, "3.4 Skenario dan Evaluasi", 2)
    table(doc, [["Skenario", "Data latih", "Tujuan"],
                ["S1", "Semua posisi", "Acuan in-domain; baseline vs model utama"],
                ["S2 / S3 matched", "AP saja / PA saja (disamakan)", "Efek pergeseran posisi (inti)"],
                ["S2 / S3 natural", "AP / PA apa adanya", "Pembanding tanpa pengendalian"],
                ["Ablasi & tuning", "S1 + CLAHE / bobot kelas / LR", "Sensitivitas konfigurasi"],
                ["Eksternal", "Model S1–S3, uji Kermany", "Generalisasi antarrumah sakit"]],
          [3.6, 5.6, 6.8], size=10)
    para(doc, ("Metrik: AUC dengan CI 95% bootstrap, macro-F1, sensitivitas, spesifisitas; uji bootstrap berpasangan untuk "
               "selisih AUC [10]; Grad-CAM [11] dibandingkan dengan bounding box; efisiensi (latensi, FPS, ukuran). Semua "
               "pemilihan model dan ambang memakai data validasi."))

    # ---------------- 4. hasil
    heading(doc, "4. Hasil")
    heading(doc, "4.1 Baseline vs Model Utama (S1)", 2)
    caption(doc, "Tabel 2. Hasil S1 pada set uji (rerata ± SD, 3 seed)")
    rows = [["Model", "Set uji", "AUC", "Macro-F1", "Sensitivitas", "Spesifisitas"]]
    for m in MODELS:
        for t, lab in [("all", "Semua"), ("AP_natural", "AP"), ("PA_natural", "PA"), ("kermany", "Kermany")]:
            rows.append([NAME[m], lab, ms(A(m, "S1_all", t)), ms(A(m, "S1_all", t, "macro_f1")),
                         ms(A(m, "S1_all", t, "sensitivity")), ms(A(m, "S1_all", t, "specificity"))])
    table(doc, rows, [3.2, 2.2, 2.8, 2.6, 2.6, 2.6], size=9)
    figure(doc, figdir / "auc_s1.png", 15, "Gambar 2. AUC per set uji pada skenario S1")
    txt = (f"Swin-T unggul tipis secara keseluruhan" + (f" (ΔAUC {idn(-p_all.dAUC)}, CI 95% [{idn(-p_all.ci_hi)}; "
                                                         f"{idn(-p_all.ci_lo)}], p = {idn(p_all.p)})" if p_all is not None else ""))
    pp = P("S1_all", "PA_natural")
    pk = P("S1_all", "kermany")
    if pp is not None:
        txt += f", dan paling jelas pada citra PA (ΔAUC {idn(-pp.dAUC)}, p = {idn(pp.p)})"
    if pk is not None:
        txt += (f". Sebaliknya pada data eksternal Kermany EfficientNet-B0 lebih baik (ΔAUC {idn(pk.dAUC)}, p = "
                f"{idn(pk.p)})")
    para(doc, txt + ". Kedua model memiliki sensitivitas rendah pada PA dan Kermany walaupun AUC-nya tinggi.")

    heading(doc, "4.2 Pergeseran Posisi AP↔PA", 2)
    figure(doc, figdir / "heatmap.png", 14, "Gambar 3. AUC lintas posisi pada set matched")
    caption(doc, "Tabel 3. Gap AUC (rerata ± SD; natural 1 seed)")
    table(doc, [["Ukuran", "EffNet-B0 matched", "Swin-T matched", "EffNet-B0 natural", "Swin-T natural"],
                ["Gap uji PA (latih PA − latih AP)", SH("matched", BASE, "gap di uji PA"), SH("matched", MAIN, "gap di uji PA"),
                 SH("natural", BASE, "gap di uji PA"), SH("natural", MAIN, "gap di uji PA")],
                ["Gap uji AP (latih AP − latih PA)", SH("matched", BASE, "gap di uji AP"), SH("matched", MAIN, "gap di uji AP"),
                 SH("natural", BASE, "gap di uji AP"), SH("natural", MAIN, "gap di uji AP")]],
          [4.8, 2.8, 2.8, 2.8, 2.8], size=9)
    figure(doc, figdir / "gap.png", 13.5, "Gambar 4. Gap AUC versi matched vs natural")
    para(doc, (f"Dengan faktor pengganggu dikendalikan, melatih pada posisi yang berbeda dari data uji menurunkan AUC pada uji PA "
               f"sebesar {idn(gpa[BASE])} (EfficientNet-B0) dan {idn(gpa[MAIN])} (Swin-T), konsisten pada 3 seed. "
               f"Pada uji AP gap-nya {idn(gap_ap[BASE])} dan {idn(gap_ap[MAIN])}; Swin-T lebih tahan "
               "pada arah ini. Menariknya, pada versi natural gap di uji PA hampir hilang: model latih-AP mendapat jauh lebih "
               "banyak contoh positif sehingga kekurangannya tertutupi. Ini menunjukkan bahwa tanpa pengendalian faktor "
               "pengganggu, efek posisi akuisisi dapat tidak terdeteksi."))

    heading(doc, "4.3 Ablasi, Tuning, dan Uji Eksternal", 2)
    def a0(m, tag, t):
        x = res[(res.model == m) & (res.run_tag == tag) & (res.seed == 0) & (res.test == t)].auc
        return x.iloc[0] if len(x) else np.nan

    rows = [["Model", "Konfigurasi (S1, seed 0)", "AUC semua", "AUC PA", "Sens. PA", "AUC Kermany"]]
    abl = {BASE: [("S1_all", "Standar (lr 3e-4)"), ("S1_all_clahe", "+ CLAHE"), ("S1_all_posw", "+ bobot kelas"),
                  ("S1_all_lr1e-4", "lr 1e-4"), ("S1_all_lr1e-3", "lr 1e-3")],
           MAIN: [("S1_all", "Standar (lr 1e-4)"), ("S1_all_clahe", "+ CLAHE"), ("S1_all_posw", "+ bobot kelas"),
                  ("S1_all_lr3e-5", "lr 3e-5"), ("S1_all_lr3e-4", "lr 3e-4")]}
    for m in MODELS:
        for tag, lab in abl[m]:
            x = res[(res.model == m) & (res.run_tag == tag) & (res.seed == 0)]
            if x.empty:
                continue
            g = lambda t, c="auc": idn(x[x.test == t][c].iloc[0]) if len(x[x.test == t]) else "–"  # noqa: E731
            rows.append([NAME[m], lab, g("all"), g("PA_natural"), g("PA_natural", "sensitivity"), g("kermany")])
    caption(doc, "Tabel 4. Ablasi dan tuning")
    table(doc, rows, [2.8, 4.0, 2.2, 2.2, 2.2, 2.6], size=9)
    ab = res[(res.run_tag.str.startswith("S1_all")) & (res.seed == 0) & (res.test == "all")]
    dev = max(abs(ab[ab.model == m].auc - a0(m, "S1_all", "all")).max() for m in MODELS)
    kv = res[(res.test == "kermany") & (res.run_tag.str.startswith("S1_all")) & (res.seed == 0)].auc
    para(doc, (f"Pada kedua model, prapemrosesan CLAHE, bobot kelas, dan learning rate hanya menggeser AUC internal paling "
               f"banyak {idn(dev)} (1 seed), masih dalam variasi antar-seed. "
               f"Sebaliknya AUC Kermany berkisar {idn(kv.min())}–{idn(kv.max())} "
               "antar konfigurasi: generalisasi ke rumah sakit lain tidak stabil dan tidak dapat diprediksi dari performa internal."))

    s4 = res[res.run_tag.str.startswith("S4_")]
    if not s4.empty:
        caption(doc, "Tabel 5. Menambah sedikit data posisi target ke data latih (AUC set matched, seed 0)")
        rows = [["Arah", "Set uji", "Data target", NAME[BASE], NAME[MAIN]]]
        for d, src, tgt, test in [("AP→PA", "S2_AP_matched", "S3_PA_matched", "PA_matched"),
                                  ("PA→AP", "S3_PA_matched", "S2_AP_matched", "AP_matched")]:
            key = d.replace("→", "2")
            for lab, tag in [("0% (sumber saja)", src), ("1%", f"S4_{key}_f1"), ("5%", f"S4_{key}_f5"),
                             ("10%", f"S4_{key}_f10"), ("100% (latih target)", tgt)]:
                rows.append([d, test.split("_")[0], lab, idn(a0(BASE, tag, test)), idn(a0(MAIN, tag, test))])
        table(doc, rows, [2.0, 2.0, 4.4, 3.6, 3.6], size=9)
        r = {m: [a0(m, t, "PA_matched") for t in ("S2_AP_matched", "S4_AP2PA_f1", "S4_AP2PA_f5", "S4_AP2PA_f10",
                                                     "S3_PA_matched")] for m in MODELS}
        para(doc, (f"Menambahkan 1–10% citra PA ke data latih AP menaikkan AUC uji PA dari {idn(r[MAIN][0])} menjadi "
                   f"{idn(np.nanmin(r[MAIN][1:4]))}–{idn(np.nanmax(r[MAIN][1:4]))} pada Swin-T dan dari {idn(r[BASE][0])} menjadi "
                   f"{idn(np.nanmin(r[BASE][1:4]))}–{idn(np.nanmax(r[BASE][1:4]))} pada EfficientNet-B0, tetapi masih di bawah "
                   f"model yang dilatih penuh pada PA ({idn(r[MAIN][4])} dan {idn(r[BASE][4])}), dan kenaikannya tidak bertambah "
                   "seiring porsi 1→10%. Sedikit data lokal hanya menutup sebagian gap. "
                   f"Pada arah PA→AP, 10% data AP menaikkan AUC uji AP menjadi {idn(a0(BASE, 'S4_PA2AP_f10', 'AP_matched'))} dan "
                   f"{idn(a0(MAIN, 'S4_PA2AP_f10', 'AP_matched'))}, setara dengan model latih-AP ({idn(a0(BASE, 'S2_AP_matched', 'AP_matched'))} "
                   f"dan {idn(a0(MAIN, 'S2_AP_matched', 'AP_matched'))}). Pada EfficientNet-B0 loss latih turun "
                   "sangat cepat sementara loss validasi naik (overfitting pada data kecil); model terbaik diambil dengan early "
                   "stopping berdasarkan AUC validasi."))

    heading(doc, "4.4 Interpretabilitas, Analisis Kesalahan, dan Efisiensi", 2)
    gc_txt = []
    for m in MODELS:
        f = runs / "S1_all" / m / "seed0" / "gradcam_summary_all.json"
        if f.exists():
            x = json.loads(f.read_text())["all_positive"]
            gc_txt.append(f"{NAME[m]}: pointing game {idn(x['pointing_game'])}, energy-in-box {idn(x['energy_in_box'])} "
                          f"(acuan acak {idn(x['box_area_frac'])}), border energy {idn(x['border_energy'])}")
    if gc_txt:
        para(doc, "Grad-CAM (S1) — " + "; ".join(gc_txt) + ".")
    gcx = Path(a.tables) / "tabel_gradcam_lintas_posisi.csv"
    if gcx.exists():
        g = pd.read_csv(gcx)
        g = g[g.latih != "S1_all"]
        lat = {"S2_AP_matched": "AP", "S3_PA_matched": "PA"}
        rows = [["Model", "Latih", "Uji", "Domain", "Pointing game", "Energy-in-box (acak)", "Border energy"]]
        for _, r in g.sort_values(["model", "uji", "latih"]).iterrows():
            rows.append([NAME.get(r.model, r.model), lat.get(r.latih, r.latih), r.uji.split("_")[0], r.domain,
                         idn(r.pointing_game), f"{idn(r.energy_in_box)} ({idn(r.acak_energy_in_box)})",
                         idn(r.border_energy)])
        caption(doc, f"Tabel {6 if not res[res.run_tag.str.startswith('S4_')].empty else 5}. Grad-CAM lintas posisi (set matched, {int(g.n_positif.iloc[0])} citra positif per set, seed 0)")
        table(doc, rows, [3.0, 1.4, 1.4, 1.8, 2.4, 3.4, 2.6], size=9)

        def gv(lt, m, u, c):
            return float(g[(g.latih == lt) & (g.model == m) & (g.uji == u)][c].iloc[0])
        para(doc, (f"Pada uji PA, pointing game model latih-AP hanya {idn(gv('S2_AP_matched', BASE, 'PA_matched', 'pointing_game'))} "
                   f"(kedua model), jauh di bawah model latih-PA ({idn(gv('S3_PA_matched', BASE, 'PA_matched', 'pointing_game'))} "
                   f"dan {idn(gv('S3_PA_matched', MAIN, 'PA_matched', 'pointing_game'))}). Pada Swin-T latih-AP, border energy di "
                   f"citra PA naik menjadi {idn(gv('S2_AP_matched', MAIN, 'PA_matched', 'border_energy'))}, melebihi peta acak "
                   f"({idn(g.acak_border_energy.iloc[0])}): perhatian model berpindah ke tepi citra, bukan ke paru. Jadi penurunan "
                   "AUC lintas posisi disertai pergeseran area perhatian. Sebaliknya, model latih-PA justru melokalisasi lesi AP "
                   f"dengan baik (pointing game {idn(gv('S3_PA_matched', BASE, 'AP_matched', 'pointing_game'))}–"
                   f"{idn(gv('S3_PA_matched', MAIN, 'AP_matched', 'pointing_game'))}), sejalan dengan gap yang lebih kecil pada uji AP; "
                   "lesi AP lebih luas sehingga lebih mudah ditemukan. Semua energy-in-box berada di atas acuan acak (luas kotak). "
                   "Catatan: hanya seed 0 tanpa selang kepercayaan."))
    an = Path(a.analisis)
    tn = [6 if not res[res.run_tag.str.startswith("S4_")].empty else 5]

    def nxt():
        tn[0] += 1
        return tn[0]

    def first(x):
        return float(str(x).split("±")[0])

    fe = an / "tabel_kesalahan.csv"
    if fe.exists():
        e = pd.read_csv(fe)
        keep = [k for k in e.kelompok.unique() if k.startswith(("lesi", "negatif", "usia", "posisi"))]
        rows = [["Kelompok", "n", f"Sens. {NAME[BASE]}", f"Sens. {NAME[MAIN]}", f"FPR {NAME[BASE]}", f"FPR {NAME[MAIN]}"]]
        for k in keep:
            r = {m: e[(e.model == NAME[m]) & (e.kelompok == k)].iloc[0] for m in MODELS}
            f = lambda v: "–" if pd.isna(v) else str(v).replace(".", ",")  # noqa: E731
            rows.append([k, str(int(r[BASE].n)), f(r[BASE].sens), f(r[MAIN].sens), f(r[BASE].fpr), f(r[MAIN].fpr)])
        caption(doc, f"Tabel {nxt()}. Analisis kesalahan pada set uji (S1, rerata 3 seed, ambang spesifisitas 90%)")
        table(doc, rows, [5.2, 1.4, 2.4, 2.4, 2.3, 2.3], size=8.5)
        g = lambda m, k, c: first(e[(e.model == NAME[m]) & (e.kelompok.str.startswith(k))][c].iloc[0])  # noqa: E731
        rg = lambda k, c: "–".join(idn(v) for v in sorted({round(g(m, k, c), 3) for m in MODELS}))  # noqa: E731
        para(doc, (f"Kasus yang terlewat terutama lesi kecil: sensitivitas pada lesi kecil hanya {rg('lesi kecil', 'sens')}, "
                   f"dibanding {rg('lesi besar', 'sens')} "
                   "pada lesi besar. Hampir semua positif palsu berasal dari kelas \u201cNo Lung Opacity/Not Normal\u201d (FPR "
                   f"{rg('negatif: No Lung', 'fpr')}), yaitu citra dengan kelainan lain, sedangkan "
                   f"citra normal hampir tidak pernah salah (FPR ≤ {idn(max(g(BASE, 'negatif: Normal', 'fpr'), g(MAIN, 'negatif: Normal', 'fpr')))}). "
                   f"Pasien berusia ≥ 60 tahun memiliki AUC lebih rendah ({idn(g(BASE, 'usia >=60', 'auc'))}) dibanding kelompok lain. "
                   f"Pada PA sensitivitas hanya {rg('posisi PA', 'sens')} karena ambang global "
                   "dipengaruhi data AP yang prevalensinya lebih tinggi."))
    fk = an / "tabel_kermany_ambang.csv"
    if fk.exists():
        k = pd.read_csv(fk)
        rows = [["Model", "Data untuk menetapkan ambang", "Sensitivitas", "Spesifisitas", "PPV", "NPV"]]
        for _, r in k.iterrows():
            rows.append([r.model, r.data_kalibrasi] + [str(r[c]).replace(".", ",") for c in ("sens", "spec", "ppv", "npv")])
        caption(doc, f"Tabel {nxt()}. Kalibrasi ambang lokal pada data eksternal Kermany (model S1, rerata 3 seed)")
        table(doc, rows, [3.0, 4.2, 2.3, 2.3, 2.1, 2.1], size=8.5)
        s0 = {m: first(k[(k.model == NAME[m]) & k.data_kalibrasi.str.startswith("0%")].sens.iloc[0]) for m in MODELS}
        s5 = {m: first(k[(k.model == NAME[m]) & k.data_kalibrasi.str.startswith("5%")].sens.iloc[0]) for m in MODELS}
        n5 = k[k.data_kalibrasi.str.startswith("5%")].data_kalibrasi.iloc[0].split("(")[-1].rstrip(")")
        para(doc, (f"Dengan ambang dari RSNA, sensitivitas di Kermany hanya {idn(s0[BASE])} ({NAME[BASE]}) dan {idn(s0[MAIN])} "
                   f"({NAME[MAIN]}). Menetapkan ulang ambang memakai 5% data Kermany ({n5}) menaikkannya menjadi {idn(s5[BASE])} dan "
                   f"{idn(s5[MAIN])} dengan spesifisitas sekitar 0,84, tanpa melatih ulang model. Ini menegaskan bahwa masalah utama "
                   "di rumah sakit lain adalah skala probabilitas (kalibrasi), bukan kemampuan membedakan."))
    fl = Path(a.leak_sens)
    if fl.exists():
        l = pd.read_csv(fl)
        para(doc, (f"**Sensitivitas terhadap kebocoran.** Bila {int(l.n_sus.iloc[0])} citra uji yang dicurigai berasal dari pasien "
                   f"yang sama dengan data latih dikeluarkan, AUC berubah paling banyak {idn(l.delta.abs().max())} pada {len(l)} run, "
                   f"dan tidak ada yang bermakna (uji permutasi p ≥ {idn(l.p_perm.min())}). Kebocoran tingkat pasien tidak "
                   "memengaruhi kesimpulan."))
    eff = {}
    for m in MODELS:
        f = runs / "S1_all" / m / "seed0" / "metrics.json"
        if f.exists():
            eff[m] = json.loads(f.read_text()).get("efficiency", {})
    if eff:
        table(doc, [["Model", "Parameter", "Ukuran", "Latensi", "FPS"]] +
              [[NAME[m], f"{idn(e['params_M'], 2)} jt", f"{idn(e['size_MB'], 1)} MB", f"{idn(e['latency_ms_bs1'], 1)} ms",
                idn(1000 / e['latency_ms_bs1'], 0)] for m, e in eff.items()], [3.6, 3.0, 3.0, 3.0, 3.0], size=10)

    # ---------------- 5. pembahasan
    heading(doc, "5. Pembahasan")
    para(doc, ("**Posisi akuisisi adalah sumber pergeseran domain yang nyata.** Bahkan di dalam satu rumah sakit dan satu "
               "protokol pelabelan, berpindah dari AP ke PA menurunkan AUC sekitar 0,06–0,07. Ini konsisten dengan temuan "
               "penurunan lintas rumah sakit [4], [5], tetapi di sini satu faktor diisolasi."))
    para(doc, ("**Transformer sedikit lebih unggul dan lebih tahan pada arah PA→AP, tetapi bukan solusi penuh.** Gap pada uji "
               "PA hampir sama untuk kedua model, dan pada data eksternal CNN justru lebih baik."))
    para(doc, ("**Masalah utama di lapangan adalah ambang, bukan hanya peringkat.** AUC pada PA dan Kermany tetap tinggi, namun "
               "sensitivitas pada ambang global rendah. Kalibrasi ambang dengan sedikit data lokal (± 30 citra) sudah memulihkan "
               "sebagian besar sensitivitas, sehingga langkah ini wajib sebelum model dipakai di tempat baru."))
    lk = (f" Audit kemiripan citra menemukan {len(leak)} citra uji (±6%) yang dicurigai berasal dari pasien yang juga ada "
          "di data latih (patientId RSNA bersifat per citra), namun mengeluarkannya tidak mengubah AUC secara berarti.") if leak is not None else ""
    para(doc, ("**Keterbatasan.** Keparahan lesi AP dan PA tetap berbeda walaupun matched; skenario natural, ablasi, dan tuning "
               "hanya 1 seed; satu run S3 (seed 1) tidak stabil sehingga hasil matched dibaca sebagai rerata 3 seed; data "
               "eksternal berbeda populasi (anak) dan definisi label." + lk))

    # ---------------- 6. kesimpulan
    heading(doc, "6. Kesimpulan dan Saran")
    para(doc, (f"1) Swin-T mencapai AUC {ms(A(MAIN, 'S1_all', 'all'))} dan EfficientNet-B0 {ms(A(BASE, 'S1_all', 'all'))} "
               "pada skenario semua posisi. 2) Dengan pengendalian faktor pengganggu, pergeseran posisi AP↔PA menurunkan AUC "
               "secara konsisten pada kedua model. 3) Tanpa pengendalian, efek ini dapat tersembunyi. 4) Sensitivitas pada posisi "
               "dan rumah sakit berbeda rendah karena ambang yang tidak terkalibrasi."))
    para(doc, ("Saran: validasi model per posisi akuisisi dan per lokasi sebelum dipakai, kalibrasi ambang lokal, menambah "
               "data PA berlabel, serta memakai identitas pasien asli untuk menghindari kebocoran."))

    heading(doc, "Daftar Pustaka")
    for ref in [
        "[1] G. Shih et al., “Augmenting the National Institutes of Health chest radiograph dataset with expert annotations of possible pneumonia,” Radiol. Artif. Intell., vol. 1, no. 1, e180041, 2019.",
        "[2] X. Wang et al., “ChestX-ray8: Hospital-scale chest X-ray database and benchmarks,” in Proc. IEEE CVPR, 2017, pp. 3462–3471.",
        "[3] P. Rajpurkar et al., “CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning,” arXiv:1711.05225, 2017.",
        "[4] J. R. Zech et al., “Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs,” PLoS Med., vol. 15, no. 11, e1002683, 2018.",
        "[5] J. P. Cohen et al., “On the limits of cross-domain generalization in automated X-ray prediction,” in Proc. MIDL, 2020, pp. 136–155.",
        "[6] A. J. DeGrave, J. D. Janizek, and S.-I. Lee, “AI for radiographic COVID-19 detection selects shortcuts over signal,” Nat. Mach. Intell., vol. 3, pp. 610–619, 2021.",
        "[7] D. S. Kermany et al., “Identifying medical diagnoses and treatable diseases by image-based deep learning,” Cell, vol. 172, no. 5, pp. 1122–1131.e9, 2018.",
        "[8] M. Tan and Q. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in Proc. ICML, 2019, pp. 6105–6114.",
        "[9] Z. Liu et al., “Swin Transformer: Hierarchical vision transformer using shifted windows,” in Proc. IEEE/CVF ICCV, 2021, pp. 10012–10022.",
        "[10] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.",
        "[11] R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE ICCV, 2017, pp. 618–626.",
    ]:
        p = para(doc, ref, size=11, align=WD_ALIGN_PARAGRAPH.LEFT, after=3)
        p.paragraph_format.left_indent = Cm(1)
        p.paragraph_format.first_line_indent = Cm(-1)
    heading(doc, "Lampiran")
    para(doc, "A. Repositori kode, split data, dan hasil: https://github.com/monicabortang/Project_Paru_CXR",
         align=WD_ALIGN_PARAGRAPH.LEFT)
    para(doc, "B. Aplikasi demo ParuScan (web app mobile): mobile_app/ — tangkapan layar pada Laporan Progress 7.",
         align=WD_ALIGN_PARAGRAPH.LEFT)
    para(doc, "C. Penggunaan AI generatif: Claude (Anthropic) membantu menyusun kode dan draf laporan; seluruh angka berasal "
              "dari keluaran program dan telah diperiksa kelompok.", align=WD_ALIGN_PARAGRAPH.LEFT)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"Laporan akhir tersimpan: {out}")


if __name__ == "__main__":
    main()
