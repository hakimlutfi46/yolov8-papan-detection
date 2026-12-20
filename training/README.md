# Training ulang model deteksi papan ukur (`peil_schaal`)

Melatih ulang model dari nol dengan pengaturan yang sama seperti `model/best.pt` lama (dataset lama hilang).
Model lama dipakai sebagai acuan spesifikasi, alat bantu label (opsional), dan pembanding.

| Notebook | Fungsi |
|---|---|
| `01_preparation.ipynb` | Cek foto & label di `raw/` → auto-label opsional (model lama) → validasi label → split train/val 80/20 seed 0 → `dataset/` + `data.yaml` → cek visual |
| `02_training.ipynb` | Load dataset → training YOLOv8n (setting model lama) → evaluasi (precision, recall, mAP, confusion matrix, kurva, pembanding model lama) → simpan model terbaik ke `best_model/` → inference di foto `source_data/`. Model lama (`model/best.pt`) hanya dibaca, tidak diubah |

Spesifikasi model lama ada di bagian atas notebook 02.

## Folder

```
training/
  raw/images/   <- taruh SEMUA foto di sini (sumber asli, backup ke Google Drive)
  raw/labels/   <- label YOLO (.txt, nama sama dengan foto)
  dataset/      hasil notebook 01, dibuat ulang tiap split (tidak masuk git)
  runs/         hasil notebook 02 per run: model, grafik, evaluasi, metrics.json (tidak masuk git)
  best_model/   model terbaik (best.pt + metrics.json) dari notebook 02 Tahap 6
```

## 1. Setup PC (sekali saja)

Alurnya: **cek PC → install yang kurang → cek hasil install**. Jalankan perintah di terminal (PowerShell / CMD).
Setiap cek harus lolos sebelum lanjut ke langkah berikutnya.

**GPU opsional.** Training bisa di CPU (notebook otomatis memakai CPU bila GPU tidak terdeteksi), hanya jauh lebih lama:
perkiraan kasar 5–15 jam untuk ±300 foto × 100 epoch, dibanding puluhan menit di GPU. Langkah yang beda untuk
jalur CPU ditandai **[CPU]**.

### 1.1 Cek sebelum install

| Cek | Perintah | Lolos bila | Tidak lolos |
|---|---|---|---|
| Python | `python --version` | `Python 3.10.x`–`3.12.x` | install Python 3.12, centang **Add Python to PATH** |
| Git | `git --version` | muncul versi git | install Git |
| Driver GPU | `nvidia-smi` | muncul nama GPU dan `CUDA Version: XX.X` | install/update driver NVIDIA |
| VS Code | buka VS Code → Extensions | extension **Python** dan **Jupyter** terpasang | install kedua extension |

Catat angka `CUDA Version` dari `nvidia-smi`: itu versi CUDA **tertinggi** yang didukung driver,
dipakai untuk memilih PyTorch di 1.3.

Alat label: **X-AnyLabeling** (membaca label YOLO langsung); alternatif Roboflow atau CVAT.

### 1.2 Ambil repo

```
git clone https://github.com/hakimlutfi46/yolov8-papan-detection.git
cd yolov8-papan-detection
```

Sudah pernah clone: cukup `git pull`. Semua perintah berikutnya dijalankan dari folder ini (root repo).

### 1.3 Install paket Python

**Urutan penting:**

```
python -m venv venv
venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/<versi-cuda>
venv\Scripts\pip install -r requirements.txt ipykernel
```

- `<versi-cuda>` (contoh `cu126`): ambil dari https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA).
  Pilih versi CUDA yang **sama atau lebih rendah** dari `CUDA Version` di `nvidia-smi`.
- Torch CUDA **harus duluan**. Kalau `requirements.txt` duluan, `ultralytics` memasang torch versi CPU.
- **[CPU]** lewati baris `torch` di atas; `requirements.txt` otomatis memasang torch versi CPU.
- `requirements.txt` = `ultralytics`, `opencv-python`, `numpy`, `pandas`, `matplotlib`.
  `ipykernel` supaya venv bisa dipilih sebagai kernel notebook.

### 1.4 Cek setelah install

**a. PyTorch melihat GPU**

```
venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Lolos: versi berakhiran `+cuXXX`, lalu `True`, lalu nama GPU.
**[CPU]** cek ini dilewati (hasil `+cpu False` memang normal untuk jalur CPU).
Tidak lolos (`+cpu`, `False`, atau error): install ulang torch CUDA dengan tambahan `--force-reinstall`:

```
venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/<versi-cuda> --force-reinstall
```

**b. Cek bawaan Ultralytics**

```
venv\Scripts\yolo checks
```

Lolos:
- baris pertama `... torch-<versi>+cuXXX CUDA:0 (<nama GPU>, <memori>)`, bukan `+cpu CPU (...)`;
- `GPU` berisi nama GPU, `GPU count` = 1, `CUDA` berisi versi (bukan `None`);
- daftar paket di bawahnya tanpa tanda ❌ atau `WARNING`.

Tidak lolos: torch `+cpu` / `CUDA None` → ulangi a; ada paket ❌ → `venv\Scripts\pip install -r requirements.txt`.
**[CPU]** `+cpu CPU (...)` dan `CUDA None` normal; cukup pastikan tidak ada paket ❌.

**c. Model jalan di GPU** (model lama + 1 foto contoh)

```
venv\Scripts\yolo predict model=model/best.pt source=source_data/sample_sore.jpg device=0
```

**[CPU]** ganti `device=0` dengan `device=cpu`.

Lolos: output menulis `1 peil_schaal` tanpa error. Gambar hasil tersimpan di `runs/detect/predict/`
(hanya untuk cek, boleh dihapus; tidak masuk git).

**d. Kernel notebook**

Buka `training/01_preparation.ipynb` di VS Code → **Select Kernel** (kanan atas) → pilih `venv`.
Jalankan sel 1.1 dan 1.2.
Lolos: tidak ada error import dan `Folder proyek` menunjuk ke root repo.
Tidak lolos: `venv` tidak muncul di daftar kernel → pastikan `ipykernel` terpasang (1.3), lalu restart VS Code.

Cek a–d lolos = environment siap. Saat training pertama `yolov8n.pt` (±6 MB) diunduh otomatis (butuh internet).

## 2. Dataset (foto belum berlabel)

1. Foto sumber sangat banyak (misalnya 25.000 foto CCTV)? Pilih sebagian secara merata dengan tool:
   - simpan semua foto di folder **di luar** `training/raw/` (misalnya `F:\Yolo\foto_semua`);
   - ubah `SOURCE_DIR` (folder itu) dan `TARGET_COUNT` (jumlah foto, misalnya 500) di bagian atas
     `training/tools/select_images.py`;
   - jalankan `python training/tools/select_images.py`.

   Foto diurutkan berdasarkan nama (= urutan waktu), diambil 1 dari setiap N foto, lalu disalin ke
   `training/raw/images/` (folder sumber tidak diubah; `raw/images/` harus kosong dulu).
   Atau salin manual ke `training/raw/images/`:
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
   Tahap 3 menampilkan nama GPU, atau pesan "training di CPU" untuk jalur **[CPU]** (bukan error, training tetap jalan).
   Jalur CPU: biarkan PC tetap menyala dan tidak sleep selama training.
   Muncul `CUDA out of memory` → ubah `BATCH_SIZE = 8` di sel 1.2.
2. Bahan laporan evaluasi (Tahap 5), semua di `training/runs/<waktu>_papan_detection/`:
   - `metrics.json`: precision, recall, mAP50, mAP50-95, confusion matrix (model baru dan model lama);
   - `results.png`: kurva training per epoch;
   - `evaluasi/confusion_matrix.png`, `evaluasi/confusion_matrix_normalized.png`, `evaluasi/BoxPR_curve.png`;
   - `evaluasi_model_lama/`: grafik yang sama untuk model lama (pembanding).
3. Model terbaik tersimpan di `training/best_model/best.pt` (Tahap 6). Folder itu tidak ditimpa run berikutnya,
   kecuali `OVERWRITE_BEST = True`. Model lama `model/best.pt` tidak pernah diubah.
4. Tahap 7 (inference) menampilkan deteksi model baru vs lama di foto `source_data/`.

Bobot baru tidak akan identik dengan model lama (dataset beda); yang disamakan arsitektur dan pengaturan training.
