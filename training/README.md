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

## Langkah

1. Foto ke `training/raw/images/`: target 150–300 foto, kondisi beragam (siang/sore/malam, air tinggi/rendah,
   sudut beda). Foto `source_data/` jangan dimasukkan (dipakai untuk uji).
2. Label dengan labelImg, Label Studio, CVAT, atau Roboflow (export format YOLO) ke `training/raw/labels/`.
   Opsional: notebook 01 dengan `RUN_AUTOLABEL = True` membuat label awal, lalu koreksi semua secara manual.
3. Jalankan notebook 01 sampai selesai.
4. GPU (sekali saja; venv masih PyTorch CPU, laptop punya RTX 3050 4GB): ambil perintah install dari
   https://pytorch.org/get-started/locally/ (Pip, CUDA), jalankan dengan `venv\Scripts\pip ... --force-reinstall`.
5. Jalankan notebook 02. Model baru di `training/runs/<waktu>_papan_detection/weights/best.pt`.
6. Model baru setara atau lebih baik di Tahap 6 → set `SAVE_AS_MAIN = True`, jalankan Tahap 7.

Bobot baru tidak akan identik dengan model lama (dataset beda); yang disamakan arsitektur dan pengaturan training.
