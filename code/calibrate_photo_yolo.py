import cv2
import numpy as np
import json
from ultralytics import YOLO

# IMAGE_PATH = "../source_data/sample_siang_cerah.jpg"
# OUTPUT_JSON = "../conf/calibration_final.json"
# MODEL_PATH = "../model/best.pt"

IMAGE_PATH = "source_data/sample_siang_cerah.jpg"
OUTPUT_JSON = "conf/calibration_final.json"
MODEL_PATH = "model/best.pt"

def order_points(pts):
    """
    Urutkan 4 titik jadi: Top-Left, Top-Right, Bottom-Right, Bottom-Left.
    Wajib diurutkan konsisten, karena cv2.getPerspectiveTransform butuh
    urutan titik yang pasti supaya hasil warp tidak terbalik/miring.
    """
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left     -> jumlah x+y terkecil
    rect[2] = pts[np.argmax(s)]  # bottom-right -> jumlah x+y terbesar

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right    -> selisih x-y terkecil
    rect[3] = pts[np.argmax(diff)]  # bottom-left  -> selisih x-y terbesar

    return rect


def detect_four_corners(roi_papan):
    """
    Tahap 2 dari skema: deteksi 4 sudut papan secara otomatis di dalam
    hasil crop YOLO, tanpa klik manual. Pakai threshold + kontur karena
    papan (terang/putih) sangat kontras dengan latar (batu/air gelap)
    setelah dicrop oleh YOLO.
    """
    gray = cv2.cvtColor(roi_papan, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu threshold: otomatis cari ambang batas terbaik antara papan & latar
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Ambil kontur terbesar -> asumsinya itu papan
    largest = max(contours, key=cv2.contourArea)

    # Coba dekati kontur jadi 4 titik (quadrilateral)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    if len(approx) == 4:
        return order_points(approx.astype(np.float32))

    # Fallback: kalau kontur tidak persis 4 titik (misal terpotong/noise),
    # pakai bounding rectangle minimum (rotated rect) sebagai perkiraan
    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)
    return order_points(box.astype(np.float32))


def main():
    model = YOLO(MODEL_PATH)
    frame = cv2.imread(IMAGE_PATH)
    if frame is None:
        print(f"❌ Gagal membaca gambar: {IMAGE_PATH}")
        return

    hasil = model.predict(frame, conf=0.5, verbose=False)[0]
    if len(hasil.boxes) == 0:
        print("❌ Papan tidak terdeteksi oleh YOLO di gambar ini.")
        return

    box = hasil.boxes[0]
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    roi_papan = frame[y1:y2, x1:x2].copy()

    corners_lokal = detect_four_corners(roi_papan)
    if corners_lokal is None:
        print("❌ Gagal mendeteksi 4 sudut papan secara otomatis.")
        print("   Cek pencahayaan/kontras gambar, atau gunakan mode klik manual sebagai fallback.")
        return

    # Konversi koordinat sudut dari koordinat lokal ROI -> koordinat frame asli
    corners_global = corners_lokal.copy()
    corners_global[:, 0] += x1
    corners_global[:, 1] += y1

    print("✅ 4 sudut papan terdeteksi otomatis:")
    print(f"   pts_original = {corners_global.tolist()}")

    # Simpan hasil untuk dipakai ulang di pipeline utama (tidak perlu deteksi ulang tiap kali)
    data = {
        "p_top_left": corners_global[0].tolist(),
        "p_top_right": corners_global[1].tolist(),
        "p_bottom_right": corners_global[2].tolist(),
        "p_bottom_left": corners_global[3].tolist(),
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(data, f, indent=4)
    print(f"✅ Disimpan ke {OUTPUT_JSON}")

    # Visualisasi hasil (opsional, buat verifikasi manual sekali)
    vis = frame.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

    for pt in corners_global.astype(int):
        cv2.circle(vis, tuple(pt), 5, (0, 255, 0), -1)
    
    max_width = 1200
    max_height = 800

    h, w = vis.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)

    preview = cv2.resize(
        vis,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow("Hasil Deteksi Otomatis", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()