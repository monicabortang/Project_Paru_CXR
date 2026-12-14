# Project_Paru_CXR — Deteksi Pneumonia pada X-ray Dada & Ketahanan terhadap Pergeseran Posisi AP/PA

Project Mata Kuliah Kecerdasan Buatan — Topik **RCH-2: AI untuk Deteksi Dini Penyakit dari Citra Medis**
Kelompok 08 · Dataset utama: RSNA Pneumonia Detection Challenge · Uji eksternal: Kermany (Guangzhou)

## Hasil utama (set uji tetap RSNA, rerata ± SD 3 seed)
| Model | AUC semua | AUC AP | AUC PA | AUC Kermany (eksternal) |
|---|---|---|---|---|
| EfficientNet-B0 | 0,885 ± 0,003 | 0,840 ± 0,006 | 0,864 ± 0,005 | 0,910 ± 0,032 |
| Swin-T | 0,892 ± 0,003 | 0,842 ± 0,002 | 0,885 ± 0,006 | 0,901 ± 0,031 |

**Pergeseran posisi (set matched):** model yang dilatih pada AP kehilangan AUC **0,068** (EfficientNet-B0) dan **0,064** (Swin-T) pada uji PA dibanding model yang dilatih pada PA. Pada pembagian *natural* efek ini hampir tak terlihat karena tertutupi perbedaan prevalensi (38% AP vs 9% PA) — alasan rancangan *matched* dipakai.
Swin-T unggul tipis secara keseluruhan (ΔAUC 0,006; p = 0,027) dan jelas pada PA (p = 0,001); EfficientNet-B0 lebih baik pada Kermany (p = 0,031). Sensitivitas pada PA dan Kermany rendah walau AUC tinggi → ambang perlu dikalibrasi per lokasi.
Rincian: `results/all_results.csv`, `results/tables/`, laporan di `laporan/`.

## Pertanyaan penelitian
1. Seberapa baik CNN (EfficientNet-B0) dan transformer (Swin-T) mendeteksi opasitas pneumonia pada RSNA (in-domain)?
2. Seberapa besar penurunan performa bila model dilatih pada satu posisi (AP) lalu diuji pada posisi lain (PA), dan sebaliknya, **setelah faktor pengganggu disamakan**?
3. Apakah area Grad-CAM sesuai dengan bounding box radiolog?
4. Seberapa jauh model bertahan di rumah sakit/perangkat lain (uji eksternal)?

## Model
| Peran | Model (timm) | Parameter | Alasan |
|---|---|---|---|
| Baseline | `efficientnet_b0` | 4,0 jt | CNN ringan dan kuat; cepat di GPU Kaggle |
| Model utama | `swin_tiny_patch4_window7_224` | 27,5 jt | Transformer hierarkis; lebih efisien data daripada ViT-B/16 pada data ±26 ribu citra; mudah dibuat Grad-CAM |

Keduanya memakai bobot ImageNet, input 224×224, AdamW + cosine LR + warmup 1 epoch, AMP, early stopping (AUC validasi, patience 4).

## Rancangan pembagian data & pengendalian faktor pengganggu
- **Split per grup pasien**, terstratifikasi *posisi × kelas* (StratifiedGroupKFold): 70% latih / 15% validasi / 15% uji.
  `patientId` RSNA pada dasarnya ID per citra. Bila file pemetaan RSNA→NIH tersedia (`--nih_map`), grup = ID pasien NIH sehingga pasien yang sama tidak mungkin muncul di latih dan uji sekaligus. Tanpa file itu, keterbatasan ini dicantumkan di laporan.
- **Satu pool uji tetap** dipakai semua skenario → perbandingan antarskenario memakai citra uji yang sama.
- **Penyamaan (matched) AP/PA:** untuk setiap kelas (*Lung Opacity*, *No Lung Opacity/Not Normal*, *Normal*) diambil jumlah citra yang sama dari AP dan PA. Ukuran data, prevalensi, dan komposisi kelas negatif menjadi identik, sehingga selisih performa tidak bisa dijelaskan oleh perbedaan prevalensi atau jumlah data. Versi *natural* tetap dilatih sebagai pembanding.
- **Dua ukuran pergeseran domain** (`src/summarize.py`):
  - *drop* = AUC(uji domain sendiri) − AUC(uji domain lain) untuk model yang sama.
  - *gap* = AUC(model latih-target) − AUC(model latih-sumber) **pada set uji yang sama** → ukuran utama, karena tidak tercampur perbedaan tingkat kesulitan citra AP vs PA.
- **AUC** = metrik utama (tidak bergantung prevalensi). Ambang klasifikasi ditetapkan di validasi sumber pada spesifisitas 90%, lalu dipakai apa adanya di domain lain.
- Signifikansi: CI 95% bootstrap terstratifikasi; selisih AUC antarmodel/antarskenario dengan bootstrap berpasangan.

## Skenario
| Kode | Latih | Uji | Tujuan |
|---|---|---|---|
| S1 | Semua posisi | all, AP, PA | Acuan in-domain |
| S2 | AP (matched & natural) | AP & PA | Pergeseran AP→PA |
| S3 | PA (matched & natural) | AP & PA | Pergeseran PA→AP |
| S4 | Sumber matched + 1/5/10% target | target | Efisiensi data target |
| S5 | (model S1) | subkelompok usia, jenis kelamin, subkelas negatif | Kesenjangan performa |
| S6 | (semua model) | Kermany / data lokal | Generalisasi antar rumah sakit & perangkat |
| Ablasi | S1 + CLAHE; S1 + pos_weight | sama | Pengaruh prapemrosesan & bobot kelas |

## Struktur repositori
```
src/prepare_data.py   DICOM -> PNG + metadata (view, usia, jenis kelamin, bbox)
src/eda.py            tabel & grafik EDA (Progress 2)
src/make_splits.py    split per pasien, set uji tetap, matched/natural, S4
src/external.py       data uji eksternal (Kermany / CSV data lokal)
src/data.py           Dataset + augmentasi
src/models.py         model timm + layer target Grad-CAM
src/train.py          pelatihan satu run
src/evaluate.py       metrik, CI, subkelompok, confusion matrix, efisiensi
src/gradcam.py        Grad-CAM + pointing game / energy-in-box / IoU / border energy
src/summarize.py      tabel laporan (mean ± std antar seed, domain shift, uji berpasangan)
scripts/run_experiments.py         grid eksperimen yang bisa dilanjutkan (grup: baseline, main, p5a, p5b, ablation_swin, s4, ...)
scripts/gradcam_lintas_posisi.py   Grad-CAM model latih AP/PA diuji di AP dan PA
scripts/audit_overfit_leak.py      audit overfitting + sensitivitas kebocoran pasien
scripts/analisis_ambang_kalibrasi.py  ambang, kalibrasi (ECE), kalibrasi ambang lokal Kermany
scripts/analisis_kesalahan.py      kesalahan per luas lesi, subkelas negatif, usia, posisi
scripts/make_progress*_report.py   laporan Progress 3–7 (.docx) dari hasil asli
scripts/make_final_report.py       Laporan Akhir (.docx)
notebooks/colab_progress3.ipynb    Progress 3: baseline (Colab)
notebooks/colab_progress4_5.ipynb  Progress 4–6: model utama, eksperimen inti, ablasi, laporan
notebooks/colab_progress7.ipynb    Progress 7: Grad-CAM lintas posisi, ablasi Swin-T, S4, rekap analisis
notebooks/kaggle_progress3.ipynb   alternatif di Kaggle
splits/               split tetap (seed 42) untuk semua skenario + daftar citra uji yang dicurigai bocor
results/              all_results.csv, tables/, analisis/, audit/, eda/
laporan/              laporan progress & laporan akhir (.docx/.pdf)
model/best.pt         bobot EfficientNet-B0 (S1, seed 0) untuk aplikasi
mobile_app/           web app HP ParuScan (Flask + PWA)
Dockerfile            image aplikasi (OpenShift / Hugging Face Spaces, port 8080)
app.py                demo Gradio sederhana
```

## Cara menjalankan
**Google Colab (disarankan):** jalankan berurutan `colab_progress3.ipynb` → `colab_progress4_5.ipynb` → `colab_progress7.ipynb`. Untuk tiap notebook: simpan token Kaggle di *Secrets* dengan nama `KAGGLE_API_TOKEN`, pilih GPU T4, lalu *Run all*. Hasil (runs, results, laporan) tersimpan di Google Drive dan pelatihan otomatis dilanjutkan bila terputus.

**Kaggle:** buka `notebooks/kaggle_progress3.ipynb` di Kaggle (GPU T4, Internet On, tambahkan data kompetisi RSNA + `paultimothymooney/chest-xray-pneumonia`). Secara manual:
```bash
python -m src.prepare_data --rsna_dir /kaggle/input/rsna-pneumonia-detection-challenge --out_dir /kaggle/working/data
python -m src.eda          --meta /kaggle/working/data/metadata.csv --img_root /kaggle/working/data
python -m src.make_splits  --meta /kaggle/working/data/metadata.csv --out /kaggle/working/splits --seed 42
python -m src.external kermany --src /kaggle/input/chest-xray-pneumonia/chest_xray --out /kaggle/working/external/kermany
python scripts/run_experiments.py --group smoke --splits /kaggle/working/splits --img_root /kaggle/working/data
python scripts/run_experiments.py --group core  --splits /kaggle/working/splits --img_root /kaggle/working/data \
       --external kermany=/kaggle/working/external/kermany/kermany.csv
python -m src.summarize
python scripts/make_final_report.py --out "laporan/08_Laporan Akhir.docx"
```

## Waktu komputasi (Google Colab, GPU T4, terukur)
| Tahap | Run | Waktu per run |
|---|---|---|
| Konversi DICOM → PNG | 1× | ±25–40 menit (sekali; disimpan sebagai cache di Drive) |
| EfficientNet-B0, data penuh (S1) | 1 | ±50 detik/epoch, 8–12 epoch |
| Swin-T, data penuh (S1) | 1 | ±2,7–3,5 menit/epoch, 10–14 epoch |
| Skenario matched / S4 (±6–7 ribu citra) | 1 | ±10–13 menit |
Total seluruh eksperimen (±50 run) ±25–30 jam GPU, dicicil beberapa sesi (runner otomatis melanjutkan).

## Reprodusibilitas
Seed split = 42; seed pelatihan = 0, 1, 2. Semua hyperparameter tersimpan di `runs/**/config.json`, metrik di `metrics.json`, dan rekap di `results/all_results.csv`.

## Data dan bobot model
Data RSNA/Kermany **tidak** disimpan di repo (lihat `.gitignore`); unduh dari Kaggle. Bobot model untuk aplikasi ada di `model/best.pt` (EfficientNet-B0, S1, seed 0, ±16 MB). Bobot run lain (Swin-T, semua seed) tersimpan di Google Drive kelompok (`Project_Paru_CXR_hasil/runs`).

## Penggunaan AI generatif
Kerangka kode disusun dengan bantuan Claude (Anthropic) lalu ditinjau, dijalankan, dan diuji oleh anggota kelompok.

> Prototipe penelitian — bukan alat diagnosis klinis.

## Aplikasi mobile ParuScan (PWA)
Web app untuk HP: ambil foto/pilih file X-ray (PNG/JPG/DICOM), lalu tampil probabilitas, keputusan pada ambang validasi, dan peta Grad-CAM. Gambar tidak disimpan di server; riwayat hanya disimpan di HP.

```bash
pip install -r requirements-mobile.txt
# sebelum model dilatih (uji tampilan saja):
python -m mobile_app.server --demo
# dengan model terlatih yang disertakan di repo:
python -m mobile_app.server --run model
```
Buka alamat `http://<IP-laptop>:8000` yang dicetak server dari browser HP (satu Wi-Fi dengan laptop). Untuk akses dari mana saja via HTTPS (dan instal "Add to Home Screen"), deploy image dari `Dockerfile` (root repo; OpenShift atau Hugging Face Spaces, port 8080):
```bash
docker build -t paruscan . && docker run -p 8080:8080 paruscan
```
