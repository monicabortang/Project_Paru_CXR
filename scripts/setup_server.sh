#!/usr/bin/env bash
# Menyiapkan Project_Paru_CXR di server HPC kampus (Linux + GPU).
# Jalankan SEKALI di server, dari folder repo:   bash scripts/setup_server.sh
set -e
ENV=paru-cxr

echo "== GPU"; nvidia-smi -L || echo "nvidia-smi tidak ada (login node tanpa GPU? cek SLURM: sinfo)"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda env list | grep -q "^$ENV " || conda create -n "$ENV" python=3.11 -y
  conda activate "$ENV"
else
  echo "conda tidak ada -> pakai venv"
  [ -d ~/venv-$ENV ] || python3 -m venv ~/venv-$ENV
  source ~/venv-$ENV/bin/activate
fi

python -m pip install -U pip
# CUDA 12.1 cocok untuk driver NVIDIA baru; sesuaikan bila nvidia-smi menunjukkan CUDA lebih lama
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install timm pydicom opencv-python-headless pandas scikit-learn matplotlib pyyaml \
                      python-docx flask ipykernel
python -m ipykernel install --user --name "$ENV" --display-name "Python ($ENV)"

python - <<'PY'
import torch
print("PyTorch", torch.__version__, "| CUDA tersedia:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

[ -f data/metadata.csv ] && echo "Data PNG: ADA ($(ls data/images | wc -l) citra)" \
                         || echo "Data PNG belum ada: salin data_png.tar dari laptop lalu: tar -xf data_png.tar"
echo "Selesai. Aktifkan lagi nanti dengan: conda activate $ENV  (atau source ~/venv-$ENV/bin/activate)"
