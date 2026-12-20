# Training ulang model deteksi papan ukur (`peil_schaal`)

Melatih ulang model dari nol dengan pengaturan yang sama seperti `model/best.pt` lama (dataset lama hilang).
Model lama dipakai sebagai acuan spesifikasi, alat bantu label (opsional), dan pembanding.

| Notebook | Fungsi |
|---|---|
| `01_preparation.ipynb` | Cek foto & label di `raw/` → auto-label opsional (model lama) → validasi label → split train/val 80/20 seed 0 → `dataset/` + `data.yaml` → cek visual |
| `02_training.ipynb` | Training YOLOv8n (setting model lama) → grafik hasil → bandingkan dengan model lama (skor val + foto `source_data/`) → ganti model utama bila `SAVE_AS_MAIN = True` (model lama diarsipkan ke `model/archive/`) |

Spesifikasi model lama ada di bagian atas notebook 02.

## Folder

```
training/
  raw/images/   <- taruh SEMUA foto di sini (sumber asli, backup ke Google Drive)
  raw/labels/   <- label YOLO (.txt, nama sama dengan foto)
  dataset/      hasil notebook 01, dibuat ulang tiap split (tidak masuk git)
  runs/         hasil notebook 02 (tidak masuk git)
```

## 1. Setup PC (sekali saja)

### 1.1 Program

| Program | Catatan |
|---|---|
| Python 3.11 | samakan dengan laptop; saat install centang **Add Python to PATH** |
| Git | untuk clone repo |
| Driver NVIDIA terbaru | cek di terminal: `nvidia-smi` harus menampilkan nama GPU |
| VS Code + extension **Python** dan **Jupyter** | untuk membuka notebook |
| X-AnyLabeling | koreksi label (membaca label YOLO langsung); alternatif: Roboflow, CVAT |

### 1.2 Repo

```
git clone https://github.com/hakimlutfi46/yolov8-papan-detection.git
cd yolov8-papan-detection
```

Sudah pernah clone: cukup `git pull`.

### 1.3 Paket Python

Dari root repo, **urutan penting**:

```
python -m venv venv
venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/<versi-cuda>
venv\Scripts\pip install -r requirements.txt ipykernel
```

- `<versi-cuda>` (contoh `cu126`): ambil dari https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA).
- Torch CUDA **harus duluan**. Kalau `requirements.txt` duluan, `ultralytics` memasang torch versi CPU
  (perbaikannya: ulangi baris torch dengan tambahan `--force-reinstall`).
- `requirements.txt` = `ultralytics`, `opencv-python`, `numpy`, `pandas`, `matplotlib`.
  `ipykernel` supaya venv bisa dipilih sebagai kernel notebook.

### 1.4 Cek

```
venv\Scripts\python -c "import torch, ultralytics; print(torch.cuda.is_available(), ultralytics.__version__)"
```

Harus `True` + versi ultralytics. `False` → cek driver (`nvidia-smi`) lalu ulangi install torch CUDA.

Butuh internet sekali saat training pertama: `yolov8n.pt` (±6 MB) diunduh otomatis.

## 2. Dataset (foto belum berlabel)

1. Salin semua foto ke `training/raw/images/`:
   - langsung di folder itu, **tanpa subfolder** (subfolder tidak dibaca);
   - format `.jpg`, `.jpeg`, `.png`, `.bmp`; nama file unik;
   - target 150–300 foto, kondisi beragam (siang/sore/malam, air tinggi/rendah, sudut beda);
   - foto `source_data/` jangan dimasukkan (dipakai untuk uji di notebook 02).
2. Buka `training/01_preparation.ipynb`, pilih kernel `venv`, ubah di sel 1.2: `RUN_AUTOLABEL = True`.
3. Jalankan sel dari atas **sampai Tahap 4 saja**. Label awal muncul di `training/raw/labels/` + `classes.txt`.
   Perhatikan angka `Tanpa deteksi`: foto itu labelnya kosong dan paling perlu dicek.
4. **Koreksi manual** semua label di X-AnyLabeling (buka folder `raw/images/`, label dari `raw/labels/`):
   kotak meleset → geser/ubah ukuran · papan terlewat → gambar kotak kelas `peil_schaal` ·
   kotak di benda lain → hapus · foto memang tanpa papan → biarkan kosong.
   Auto-label hanya tebakan model lama; tanpa koreksi, kesalahannya ikut ke model baru.
5. Kembalikan `RUN_AUTOLABEL = False`, jalankan Tahap 1, lalu Tahap 3–7.
   Tahap 5 menolak bila ada foto tanpa label atau format salah; Tahap 7 menampilkan contoh kotak (harus pas di papan).
6. **Backup** `training/raw/` (foto + label) ke Google Drive. Repo ini milik Hakim: jangan commit `training/raw/`
   kalau fotonya tidak boleh masuk repo itu.

## 3. Training

1. Buka `training/02_training.ipynb`, pilih kernel `venv`, jalankan semua sel.
   Tahap 3 harus menampilkan nama GPU; kalau tertulis CPU, ulangi setup 1.3.
   Muncul `CUDA out of memory` → ubah `BATCH_SIZE = 8` di sel 1.2.
2. Model baru: `training/runs/<waktu>_papan_detection/weights/best.pt`.
3. Lihat Tahap 6. Model baru setara atau lebih baik dari model lama → ubah `SAVE_AS_MAIN = True`, jalankan Tahap 7
   (model lama disalin dulu ke `model/archive/`).

Bobot baru tidak akan identik dengan model lama (dataset beda); yang disamakan arsitektur dan pengaturan training.
