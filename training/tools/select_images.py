"""Pilih sebagian foto dari folder besar (misalnya 25.000 foto CCTV) secara merata ke training/raw/images/.

Foto diurutkan berdasarkan nama (nama CCTV berisi tanggal-jam, jadi urutan = urutan waktu), lalu diambil
1 dari setiap N foto supaya mewakili seluruh rentang waktu (siang, malam, hari berbeda), bukan menumpuk
di satu hari saja. Foto disalin, folder sumber tidak diubah.

Cara pakai:
    1. Ubah SOURCE_DIR dan TARGET_COUNT di bawah.
    2. Dari root repo (venv aktif): python training/tools/select_images.py
"""
import shutil
from pathlib import Path

# ===== UBAH DI SINI =====
SOURCE_DIR   = Path(r"F:\Yolo\foto_semua")   # folder berisi semua foto (misalnya 25.000 foto CCTV)
TARGET_COUNT = 500                           # jumlah foto yang dipilih
# ========================

TARGET_DIR       = Path(__file__).resolve().parent.parent / "raw" / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}  # sama dengan notebook 01


def list_images(image_dir):
    """Daftar foto (jpg/png/bmp) di folder, urut nama."""
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def select_evenly(image_paths, target_count):
    """Ambil target_count foto yang tersebar merata dari daftar (1 dari setiap `step` foto)."""
    step = max(1, len(image_paths) // target_count)
    return image_paths[::step][:target_count]


def main():
    """Cek folder, pilih foto secara merata, lalu salin ke training/raw/images/."""
    if not SOURCE_DIR.is_dir():
        raise SystemExit(f"Folder sumber tidak ditemukan: {SOURCE_DIR}. Ubah SOURCE_DIR di bagian atas file ini.")
    if TARGET_COUNT < 1:
        raise SystemExit("TARGET_COUNT harus minimal 1.")
    if SOURCE_DIR.resolve() == TARGET_DIR:
        raise SystemExit("SOURCE_DIR tidak boleh sama dengan training/raw/images/. Pindahkan semua foto ke folder lain dulu.")

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    # foto lama di raw/images akan tercampur dengan pilihan baru, jadi folder harus kosong dulu
    existing_images = list_images(TARGET_DIR)
    if existing_images:
        raise SystemExit(
            f"{TARGET_DIR} sudah berisi {len(existing_images)} foto. "
            f"Pindahkan dulu isinya (beserta training/raw/labels/) ke folder lain, lalu jalankan ulang."
        )

    images = list_images(SOURCE_DIR)
    if not images:
        raise SystemExit(f"Tidak ada foto di {SOURCE_DIR}")
    selected = select_evenly(images, TARGET_COUNT)

    for image_path in selected:
        shutil.copy2(image_path, TARGET_DIR / image_path.name)

    step = max(1, len(images) // TARGET_COUNT)
    print(f"Foto di sumber : {len(images)}")
    print(f"Dipilih        : {len(selected)} (1 dari setiap {step} foto)")
    print(f"Pertama        : {selected[0].name}")
    print(f"Terakhir       : {selected[-1].name}")
    print(f"Disalin ke     : {TARGET_DIR}")


if __name__ == "__main__":
    main()
