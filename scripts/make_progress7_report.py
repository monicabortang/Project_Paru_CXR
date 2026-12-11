"""Laporan Progress 7: demo aplikasi ParuScan + draf laporan akhir + repositori rapi.

Taruh 2–4 tangkapan layar HP di laporan/demo/ (png/jpg), lalu:
  python scripts/make_progress7_report.py --week 15 --out "laporan/08_Progress 7.docx"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_progress3_report import (TEAM, TITLE, Cm, Document, Pt, WD_ALIGN_PARAGRAPH,  # noqa: E402
                                   caption, heading, para, qn, table)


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
    ap.add_argument("--week", default="15")
    ap.add_argument("--date", default="")
    ap.add_argument("--out", default="laporan/08_Progress 7.docx")
    a = ap.parse_args()

    shots = sorted([p for p in Path(a.demo_dir).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    cfg = Path(a.run) / "config.json"
    model = json.loads(cfg.read_text()).get("model", "efficientnet_b0") if cfg.exists() else "efficientnet_b0"
    mname = {"efficientnet_b0": "EfficientNet-B0", "swin_tiny_patch4_window7_224": "Swin-T"}.get(model, model)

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
    para(doc, (f"Pada minggu ke-{a.week} model hasil pelatihan ({mname}, skenario S1) dihubungkan ke aplikasi web mobile "
               "ParuScan sehingga pengguna dapat mengunggah atau memotret citra X-ray dari HP dan langsung memperoleh "
               "probabilitas, keputusan pada ambang validasi, serta peta Grad-CAM. Selain itu draf laporan akhir lengkap "
               "disusun dari hasil asli seluruh eksperimen, dan repositori dirapikan (README berisi ringkasan hasil dan "
               "cara menjalankan)."))
    caption(doc, f"Tabel 1. Status target minggu ke-{a.week}")
    table(doc, [["No", "Target Minggu Ini (sesuai timeline)", "Status", "Keterangan"],
                ["1", "Demo aplikasi berjalan dengan model terlatih", "Selesai" if shots else "Berjalan",
                 "Gambar 1" if shots else "Tangkapan layar menyusul"],
                ["2", "Draf laporan akhir", "Selesai", "08_Laporan Akhir (draf)"],
                ["3", "Repositori rapi (README, struktur, cara menjalankan)", "Selesai", "README.md"],
                ["4", "Draf slide presentasi", "Berjalan", "Dilanjutkan minggu 16"]],
          [1.0, 7.0, 2.2, 5.8])

    heading(doc, "2. Uraian Pekerjaan")
    para(doc, ("**Aplikasi ParuScan.** Server Flask (mobile_app/server.py) memuat bobot best.pt beserta ambang yang "
               "ditetapkan pada data validasi (spesifisitas 90%). Tampilan berupa Progressive Web App (dapat dipasang ke "
               "layar utama HP). Alur: pilih/potret citra (PNG, JPG, atau DICOM) → prapemrosesan sama dengan pelatihan "
               "(grayscale, pad ke persegi, 224×224) → probabilitas opasitas → keputusan dan peta Grad-CAM. Aplikasi "
               "memberi peringatan bila citra tampak bukan X-ray dada atau resolusinya rendah. Citra tidak disimpan di "
               "server; riwayat hanya disimpan di perangkat pengguna."))
    para(doc, ("**Draf laporan akhir** dibuat otomatis oleh scripts/make_final_report.py dari results/all_results.csv dan "
               "tabel ringkasan, sehingga setiap angka dapat ditelusuri ke keluaran program. **README** kini memuat tabel "
               "hasil utama, cara menjalankan di Colab/Kaggle, struktur repositori, dan cara menjalankan aplikasi."))

    heading(doc, "3. Hasil")
    if shots:
        shots_row(doc, shots[:4])
        caption(doc, "Gambar 1. Tangkapan layar aplikasi ParuScan di HP")
    else:
        para(doc, "[LENGKAPI] Tangkapan layar aplikasi (simpan di laporan/demo/, lalu jalankan ulang skrip ini).")
    caption(doc, "Tabel 2. Uji fungsional aplikasi")
    table(doc, [["No", "Skenario uji", "Hasil yang diharapkan", "Status"],
                ["1", "Unggah PNG/JPG X-ray dada", "Probabilitas, keputusan, Grad-CAM tampil", "Lulus" if shots else "[CEK]"],
                ["2", "Unggah file DICOM", "Dibaca dan diproses seperti PNG", "[CEK]"],
                ["3", "Unggah foto bukan X-ray", "Muncul peringatan", "[CEK]"],
                ["4", "Akses dari HP satu Wi-Fi", "Halaman terbuka di http://<IP-laptop>:8000", "Lulus" if shots else "[CEK]"]],
          [1.0, 5.0, 7.0, 3.0], size=10)

    heading(doc, "4. Analisis dan Interpretasi")
    para(doc, (f"Model {mname} dipilih untuk demo karena paling ringan dan cepat untuk dijalankan di laptop tanpa GPU, "
               "dengan AUC keseluruhan yang hanya sedikit di bawah Swin-T dan lebih baik pada data eksternal. Karena "
               "sensitivitas pada citra PA dan data rumah sakit lain rendah pada ambang global, aplikasi menampilkan "
               "probabilitas, bukan hanya label, dan memuat peringatan bahwa ini prototipe penelitian, bukan alat "
               "diagnosis."))
    heading(doc, "5. Kendala dan Solusi")
    table(doc, [["No", "Kendala", "Dampak", "Solusi / Rencana Penanganan"],
                ["1", "Kamera HP memotret layar/film menghasilkan pantulan dan distorsi", "Probabilitas tidak stabil",
                 "Disarankan mengunggah file asli; peringatan kualitas citra"],
                ["2", "Akses lewat Wi-Fi lokal tanpa HTTPS", "Tidak bisa dipasang sebagai aplikasi",
                 "Deploy ke Hugging Face Spaces (Dockerfile tersedia)"]],
          [1.0, 5.0, 4.5, 5.5], size=10)
    heading(doc, "6. Kontribusi Anggota")
    table(doc, [["Nama", "Tugas yang Dikerjakan", "Bukti (commit/file)", "Kontribusi (%)"],
                [TEAM[0][0], "Integrasi model ke aplikasi dan uji demo", "mobile_app/", "20"],
                [TEAM[1][0], "Draf slide presentasi", "Slide", "20"],
                [TEAM[2][0], "Bab hasil dan pembahasan laporan akhir", "Laporan akhir", "20"],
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
