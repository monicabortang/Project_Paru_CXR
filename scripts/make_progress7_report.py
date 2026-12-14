"""Laporan Progress 7: run GPU tambahan (Grad-CAM lintas posisi, ablasi Swin-T, S4, ambang/kalibrasi),
demo aplikasi ParuScan, draf laporan akhir, dan repositori rapi.

Taruh 2–4 tangkapan layar HP di laporan/demo/ (png/jpg), lalu:
  python scripts/make_progress7_report.py --week 15 --out "laporan/08_Progress 7.docx"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_progress3_report import (TEAM, TITLE, Cm, Document, Pt, WD_ALIGN_PARAGRAPH,  # noqa: E402
                                   caption, heading, idn, para, qn, table)

BASE, MAIN = "efficientnet_b0", "swin_tiny_patch4_window7_224"
NAME = {BASE: "EfficientNet-B0", MAIN: "Swin-T"}


def shots_row(doc, paths, width_cm=16.0):
    """Tangkapan layar berdampingan dalam satu tabel tanpa garis."""
    t = doc.add_table(rows=1, cols=len(paths))
    w = width_cm / len(paths) - .3
    for cell, p in zip(t.rows[0].cells, paths):
        im = Image.open(p)
        ratio = im.height / im.width
        ww = min(w, 9.0 / ratio)  # batasi tinggi ±9 cm
        r = cell.paragraphs[0]
        r.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r.add_run().add_picture(str(p), width=Cm(ww))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo_dir", default="laporan/demo")
    ap.add_argument("--run", default="runs/S1_all/efficientnet_b0/seed0", help="run yang dipakai aplikasi")
    ap.add_argument("--results", default="results/all_results.csv")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--analisis", default="results/analisis")
    ap.add_argument("--week", default="15")
    ap.add_argument("--date", default="")
    ap.add_argument("--out", default="laporan/08_Progress 7.docx")
    a = ap.parse_args()

    shots = sorted([p for p in Path(a.demo_dir).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    cfg = Path(a.run) / "config.json"
    model = json.loads(cfg.read_text()).get("model", "efficientnet_b0") if cfg.exists() else "efficientnet_b0"
    mname = {"efficientnet_b0": "EfficientNet-B0", "swin_tiny_patch4_window7_224": "Swin-T"}.get(model, model)

    res = pd.read_csv(a.results).drop_duplicates(["run_dir", "test"], keep="last") if Path(a.results).exists() else None
    gcf = Path(a.tables) / "tabel_gradcam_lintas_posisi.csv"
    gcl = pd.read_csv(gcf) if gcf.exists() else None
    kal = Path(a.analisis) / "tabel_kalibrasi.csv"
    kal = pd.read_csv(kal) if kal.exists() else None
    kam = Path(a.analisis) / "tabel_kermany_ambang.csv"
    kam = pd.read_csv(kam) if kam.exists() else None

    def a0(m, tag, t, c="auc"):
        if res is None:
            return np.nan
        x = res[(res.model == m) & (res.run_tag == tag) & (res.seed == 0) & (res.test == t)][c]
        return x.iloc[0] if len(x) else np.nan

    has_abl = res is not None and (res.run_tag.str.startswith("S1_all_") & (res.model == MAIN)).any()
    has_s4 = res is not None and res.run_tag.str.startswith("S4_").any()
    first = lambda v: float(str(v).split("±")[0])  # noqa: E731

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    para(doc, "LAPORAN PROGRESS KE-7", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    para(doc, "PROJECT MATA KULIAH KECERDASAN BUATAN", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    para(doc, TITLE, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    table(doc, [["No. Kelompok", "08"],
                ["Topik Project", "RCH-2: AI untuk Deteksi Dini Penyakit dari Citra Medis"],
                ["Dosen Pengampu", "Tegar Arifin Prasetyo"],
                ["Minggu ke- / Tanggal", f"{a.week} / {a.date or date.today().strftime('%d-%m-%Y')}"],
                ["Tautan Repositori", "https://github.com/monicabortang/Project_Paru_CXR"]],
          [4.5, 11.5], header=False, size=11, bold_first_col=True)
    para(doc, "**Anggota Kelompok**", align=WD_ALIGN_PARAGRAPH.LEFT)
    table(doc, [["No", "Nama", "NIM", "Peran"]] + [[str(i + 1), *t] for i, t in enumerate(TEAM)],
          [1.0, 7.5, 3.0, 4.5], size=11)

    heading(doc, "1. Ringkasan Progress")
    para(doc, (f"Pada minggu ke-{a.week} kelompok melengkapi eksperimen yang membutuhkan GPU (Google Colab, T4): Grad-CAM "
               "lintas posisi untuk menjawab pertanyaan penelitian 3, ablasi dan tuning learning rate Swin-T, serta skenario "
               "S4 (menambah 1/5/10% data posisi target). Seluruh hasil direkap bersama analisis ambang dan kalibrasi. Selain "
               f"itu model {mname} dihubungkan ke aplikasi web mobile ParuScan, draf laporan akhir disusun dari hasil asli, "
               "dan repositori dirapikan."))
    ok = lambda c: "Selesai" if c else "Belum"  # noqa: E731
    caption(doc, f"Tabel 1. Status target minggu ke-{a.week}")
    table(doc, [["No", "Target Minggu Ini (sesuai timeline)", "Status", "Keterangan"],
                ["1", "Grad-CAM lintas posisi (latih AP/PA × uji AP/PA)", ok(gcl is not None), "Tabel 2"],
                ["2", "Ablasi dan tuning LR Swin-T (4 run)", ok(has_abl), "Tabel 3"],
                ["3", "S4: efisiensi data posisi target (12 run)", ok(has_s4), "Tabel 4"],
                ["4", "Analisis ambang dan kalibrasi", ok(kal is not None), "Tabel 5–6"],
                ["5", "Demo aplikasi dengan model terlatih", "Selesai" if shots else "Berjalan",
                 "Gambar 1" if shots else "Tangkapan layar menyusul"],
                ["6", "Draf laporan akhir dan repositori rapi", "Selesai", "08_Laporan Akhir (draf), README.md"]],
          [1.0, 7.0, 2.2, 5.8])

    heading(doc, "2. Uraian Pekerjaan")
    para(doc, ("**Run GPU tambahan** dijalankan dengan notebooks/colab_progress7.ipynb; run yang sudah selesai otomatis dilewati "
               "sehingga dapat dicicil. **Grad-CAM lintas posisi**: model S2 (latih AP) dan S3 (latih PA) matched, seed 0, "
               "diuji pada citra positif AP dan PA matched; diukur pointing game, energy-in-box (dibandingkan luas kotak sebagai "
               "acuan acak), dan border energy (proporsi perhatian di tepi citra). **Ablasi Swin-T**: CLAHE, bobot kelas, dan "
               "learning rate 3e-5 / 3e-4 pada S1 seed 0. **S4**: data latih sumber matched ditambah 1%, 5%, atau 10% data "
               "posisi target. **Ambang/kalibrasi**: ECE sebelum dan sesudah temperature scaling, serta penetapan ulang ambang "
               "dengan sebagian kecil data Kermany."))
    para(doc, ("**Aplikasi ParuScan.** Server Flask (mobile_app/server.py) memuat best.pt beserta ambang validasi "
               "(spesifisitas 90%); tampilan berupa Progressive Web App. Alur: pilih/potret citra (PNG, JPG, DICOM) → "
               "prapemrosesan sama dengan pelatihan → probabilitas, keputusan, dan peta Grad-CAM. Citra tidak disimpan di server."))

    heading(doc, "3. Hasil")
    tn = [1]

    def cap(t):
        tn[0] += 1
        caption(doc, f"Tabel {tn[0]}. {t}")

    if gcl is not None:
        g = gcl[gcl.latih != "S1_all"]
        lat = {"S2_AP_matched": "AP", "S3_PA_matched": "PA"}
        rows = [["Model", "Latih", "Uji", "Domain", "Pointing game", "Energy-in-box (acak)", "Border energy"]]
        for _, r in g.sort_values(["model", "uji", "latih"]).iterrows():
            rows.append([NAME.get(r.model, r.model), lat.get(r.latih, r.latih), r.uji.split("_")[0], r.domain,
                         idn(r.pointing_game), f"{idn(r.energy_in_box)} ({idn(r.acak_energy_in_box)})", idn(r.border_energy)])
        cap(f"Grad-CAM lintas posisi ({int(g.n_positif.iloc[0])} citra positif per set, seed 0)")
        table(doc, rows, [3.0, 1.4, 1.4, 1.8, 2.4, 3.4, 2.6], size=9)
    if has_abl:
        rows = [["Konfigurasi Swin-T (S1, seed 0)", "AUC semua", "AUC PA", "Sens. PA", "AUC Kermany"]]
        for tag, lab in [("S1_all", "Standar (lr 1e-4)"), ("S1_all_clahe", "+ CLAHE"), ("S1_all_posw", "+ bobot kelas"),
                         ("S1_all_lr3e-5", "lr 3e-5"), ("S1_all_lr3e-4", "lr 3e-4")]:
            rows.append([lab, idn(a0(MAIN, tag, "all")), idn(a0(MAIN, tag, "PA_natural")),
                         idn(a0(MAIN, tag, "PA_natural", "sensitivity")), idn(a0(MAIN, tag, "kermany"))])
        cap("Ablasi dan tuning learning rate Swin-T")
        table(doc, rows, [5.6, 2.6, 2.6, 2.6, 2.6], size=10)
    if has_s4:
        rows = [["Arah", "Set uji", "Data target", NAME[BASE], NAME[MAIN]]]
        for d, src, tgt, test in [("AP→PA", "S2_AP_matched", "S3_PA_matched", "PA_matched"),
                                  ("PA→AP", "S3_PA_matched", "S2_AP_matched", "AP_matched")]:
            key = d.replace("→", "2")
            for lab, tag in [("0% (sumber saja)", src), ("1%", f"S4_{key}_f1"), ("5%", f"S4_{key}_f5"),
                             ("10%", f"S4_{key}_f10"), ("100% (latih target)", tgt)]:
                rows.append([d, test.split("_")[0], lab, idn(a0(BASE, tag, test)), idn(a0(MAIN, tag, test))])
        cap("S4: menambah data posisi target ke data latih (AUC set matched, seed 0)")
        table(doc, rows, [2.0, 2.0, 4.4, 3.6, 3.6], size=9)
    if kal is not None:
        rows = [["Model", "Set uji", "Versi", "Suhu T", "Brier", "ECE", "NLL"]]
        for _, r in kal.iterrows():
            rows.append([r.model, r.uji, "asli" if r.versi == "asli" else "temperature scaling"] +
                        [str(r[c]).replace(".", ",") for c in ("T", "brier", "ece", "nll")])
        cap("Kalibrasi probabilitas (model S1, rerata 3 seed)")
        table(doc, rows, [2.8, 1.8, 3.2, 2.2, 2.0, 2.0, 2.0], size=8.5)
    if kam is not None:
        rows = [["Model", "Data untuk menetapkan ambang", "Sensitivitas", "Spesifisitas", "PPV", "NPV"]]
        for _, r in kam.iterrows():
            rows.append([r.model, r.data_kalibrasi] + [str(r[c]).replace(".", ",") for c in ("sens", "spec", "ppv", "npv")])
        cap("Penetapan ulang ambang dengan sebagian data Kermany (model S1, rerata 3 seed)")
        table(doc, rows, [3.0, 4.2, 2.3, 2.3, 2.1, 2.1], size=8.5)
    if shots:
        shots_row(doc, shots[:4])
        caption(doc, "Gambar 1. Tangkapan layar aplikasi ParuScan di HP")
    else:
        para(doc, "[LENGKAPI] Tangkapan layar aplikasi (simpan di laporan/demo/, lalu jalankan ulang skrip ini).")

    heading(doc, "4. Analisis dan Interpretasi")
    if gcl is not None:
        gv = lambda lt, m, u, c: float(gcl[(gcl.latih == lt) & (gcl.model == m) & (gcl.uji == u)][c].iloc[0])  # noqa: E731
        para(doc, (f"**Grad-CAM (pertanyaan penelitian 3).** Pada citra PA, pointing game model latih-AP hanya "
                   f"{idn(gv('S2_AP_matched', BASE, 'PA_matched', 'pointing_game'))}, jauh di bawah model latih-PA "
                   f"({idn(gv('S3_PA_matched', BASE, 'PA_matched', 'pointing_game'))} dan "
                   f"{idn(gv('S3_PA_matched', MAIN, 'PA_matched', 'pointing_game'))}). Pada Swin-T latih-AP, border energy di "
                   f"citra PA mencapai {idn(gv('S2_AP_matched', MAIN, 'PA_matched', 'border_energy'))}, di atas peta acak "
                   f"({idn(gcl.acak_border_energy.iloc[0])}): fokus model memang berpindah ke tepi citra saat posisi foto berganti. "
                   "Sebaliknya model latih-PA tetap menemukan lesi AP yang lebih luas. Catatan: seed 0 saja."))
    if has_abl:
        dev = np.nanmax([abs(a0(MAIN, t, "all") - a0(MAIN, "S1_all", "all"))
                         for t in ("S1_all_clahe", "S1_all_posw", "S1_all_lr3e-5", "S1_all_lr3e-4")])
        kv = [a0(MAIN, t, "kermany") for t in ("S1_all", "S1_all_clahe", "S1_all_posw", "S1_all_lr3e-5", "S1_all_lr3e-4")]
        para(doc, (f"**Ablasi Swin-T.** Semua variasi hanya menggeser AUC internal paling banyak {idn(dev)}, sama seperti pada "
                   f"EfficientNet-B0, sehingga konfigurasi standar dipertahankan. AUC Kermany berubah lebih besar "
                   f"({idn(np.nanmin(kv))}–{idn(np.nanmax(kv))}), menandakan generalisasi eksternal tidak stabil."))
    if has_s4:
        r = {m: [a0(m, t, "PA_matched") for t in ("S2_AP_matched", "S4_AP2PA_f1", "S4_AP2PA_f5", "S4_AP2PA_f10",
                                                     "S3_PA_matched")] for m in (BASE, MAIN)}
        para(doc, (f"**S4.** Menambah 1–10% data PA menaikkan AUC uji PA Swin-T dari {idn(r[MAIN][0])} ke "
                   f"{idn(np.nanmin(r[MAIN][1:4]))}–{idn(np.nanmax(r[MAIN][1:4]))} (latih penuh PA: {idn(r[MAIN][4])}) dan "
                   f"EfficientNet-B0 dari {idn(r[BASE][0])} ke {idn(np.nanmin(r[BASE][1:4]))}–{idn(np.nanmax(r[BASE][1:4]))} "
                   f"(latih penuh PA: {idn(r[BASE][4])}); kenaikan tidak bertambah dari 1% ke 10%. Pada arah PA→AP, 10% data AP "
                   f"sudah setara dengan model latih-AP ({idn(a0(BASE, 'S4_PA2AP_f10', 'AP_matched'))} vs "
                   f"{idn(a0(BASE, 'S2_AP_matched', 'AP_matched'))} pada EfficientNet-B0)."))
    if kam is not None:
        s0 = {m: first(kam[(kam.model == NAME[m]) & kam.data_kalibrasi.str.startswith("0%")].sens.iloc[0]) for m in (BASE, MAIN)}
        s5 = {m: first(kam[(kam.model == NAME[m]) & kam.data_kalibrasi.str.startswith("5%")].sens.iloc[0]) for m in (BASE, MAIN)}
        para(doc, (f"**Ambang dan kalibrasi.** Dengan ambang RSNA, sensitivitas di Kermany hanya {idn(s0[BASE])}–{idn(s0[MAIN])}; "
                   f"menetapkan ulang ambang memakai 5% data Kermany menaikkannya menjadi {idn(s5[MAIN])}–{idn(s5[BASE])} tanpa "
                   "pelatihan ulang. Temperature scaling hanya sedikit memperbaiki ECE, jadi yang paling efektif adalah kalibrasi "
                   "ambang dengan data lokal."))
    para(doc, (f"**Demo.** Model {mname} dipilih untuk aplikasi karena paling ringan untuk CPU, AUC-nya hanya sedikit di bawah "
               "Swin-T, dan lebih baik pada data eksternal. Aplikasi menampilkan probabilitas, bukan hanya label, serta "
               "peringatan bahwa ini prototipe penelitian, bukan alat diagnosis."))

    heading(doc, "5. Kendala dan Solusi")
    table(doc, [["No", "Kendala", "Dampak", "Solusi / Rencana Penanganan"],
                ["1", "Kamera HP memotret layar/film menghasilkan pantulan dan distorsi", "Probabilitas tidak stabil",
                 "Disarankan mengunggah file asli; peringatan kualitas citra"],
                ["2", "Akses lewat Wi-Fi lokal tanpa HTTPS", "Tidak bisa dipasang sebagai aplikasi",
                 "Deploy image dari Dockerfile (OpenShift / Hugging Face Spaces)"],
                ["3", "Sesi Colab terputus di tengah run S4", "Run tertunda",
                 "Runner melewati run yang selesai; sisa run dilanjutkan dan dievaluasi ulang"]],
          [1.0, 5.0, 4.5, 5.5], size=10)
    heading(doc, "6. Kontribusi Anggota")
    table(doc, [["Nama", "Tugas yang Dikerjakan", "Bukti (commit/file)", "Kontribusi (%)"],
                [TEAM[0][0], "Run GPU tambahan di Colab dan integrasi demo", "colab_progress7.ipynb, mobile_app/", "20"],
                [TEAM[1][0], "Draf slide presentasi", "Slide", "20"],
                [TEAM[2][0], "Analisis Grad-CAM, ambang, dan kalibrasi", "results/analisis/", "20"],
                [TEAM[3][0], "Merapikan README dan repositori", "README.md", "20"],
                [TEAM[4][0], "Penyusunan laporan Progress 7 dan laporan akhir", "Laporan", "20"]],
          [4.5, 5.5, 4.2, 1.8], size=10)
    para(doc, ("**Penggunaan alat AI generatif:** Claude (Anthropic) membantu menyusun kode aplikasi dan pembuat laporan; "
               "semua angka berasal dari keluaran program. [CEK] Sesuaikan pembagian tugas dan kontribusi."))
    heading(doc, "7. Rencana Minggu Berikutnya")
    table(doc, [["No", "Kegiatan", "PIC", "Target Luaran"],
                ["1", "Finalisasi laporan akhir (PDF)", TEAM[4][0], "08_Laporan Akhir.pdf"],
                ["2", "Finalisasi slide dan latihan presentasi (±10 menit)", TEAM[1][0], "Slide"],
                ["3", "Demo langsung aplikasi saat presentasi", TEAM[0][0], "Demo"],
                ["4", "Unggah bobot model dan rilis repositori", TEAM[3][0], "Tautan bobot + tag rilis"]],
          [1.0, 7.5, 4.0, 3.5], size=10)
    heading(doc, "Lampiran")
    para(doc, "A. Repositori: https://github.com/monicabortang/Project_Paru_CXR", align=WD_ALIGN_PARAGRAPH.LEFT)
    para(doc, "B. Menjalankan aplikasi: python -m mobile_app.server --run " + a.run.replace("\\", "/"),
         align=WD_ALIGN_PARAGRAPH.LEFT)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"Laporan tersimpan: {out}")


if __name__ == "__main__":
    main()
