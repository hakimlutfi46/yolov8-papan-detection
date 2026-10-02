import cv2
import numpy as np
import time
from datetime import datetime, timedelta, timezone
import json
import sys
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt


# --- KONFIGURASI PATH & SISTEM ---
SOURCE_FOLDER = "source_data"       
CSV_OUTPUT = "output_data/data.csv"    
IMAGE_OUTPUT_FOLDER = "output_data/processed_images/" 
CALIB_FILE = "conf/calibration_final.json"     
INPUT_TIMEZONE = "WIB"
# SOURCE_FOLDER = "../source_data"       
# CSV_OUTPUT = "../output_data/data.csv"    
# IMAGE_OUTPUT_FOLDER = "../output_data/processed_images/" 
# CALIB_FILE = "../conf/calibration_final.json"     
# INPUT_TIMEZONE = "WIB"

# --- DEFINISI ZONA WAKTU ---
UTC = timezone.utc
WIB = timezone(timedelta(hours=7))

# --- HELPER FUNCTIONS ---
def load_calibration():
    try:
        with open(CALIB_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"ERROR: {CALIB_FILE} not found!")
        sys.exit()
    except json.JSONDecodeError:
        print(f"ERROR: {CALIB_FILE} is corrupted or invalid format.")
        sys.exit()

def map_value(x, in_min, in_max, out_min, out_max):
    if in_max - in_min == 0: 
        return out_min
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

def get_status(meter):
    cm = meter * 100
    if cm >= 150: return "EVAKUASI"
    elif cm >= 100: return "WASPADA"
    elif cm >= 50: return "NORMAL"
    else: return "AMAN"

def is_file_ready(filepath):
    if not os.path.exists(filepath): return False
    if os.path.getsize(filepath) == 0: return False
    try:
        with open(filepath, 'rb') as f:
            try:
                f.seek(-2, os.SEEK_END)
                end_bytes = f.read()
                return end_bytes == b'\xff\xd9'
            except OSError:
                return False
    except Exception:
        return False

def get_wib_time():
    utc_now = datetime.now(timezone.utc)
    wib_now = utc_now + timedelta(hours=7)
    return wib_now

def process_image(image_path, calib):
    # Cek apakah file utuh
    if not is_file_ready(image_path):
        print(f"Skipping {os.path.basename(image_path)}: File corrupt / not ready.")
        return None

    frame = cv2.imread(image_path)
    if frame is None: return None

    filename = os.path.basename(image_path)
    
    # --- LOGIKA WAKTU ---
    try:
        name_clean = os.path.splitext(filename)[0].replace("res_", "")
        dt_obj = datetime.strptime(name_clean, "%Y%m%d_%H%M%S")
        
        if INPUT_TIMEZONE == "UTC":
            dt_obj = dt_obj.replace(tzinfo=UTC)
            dt_final = dt_obj.astimezone(WIB)   
        else:
            dt_final = dt_obj.replace(tzinfo=WIB)
        
        timestamp_str = dt_final.strftime("%Y-%m-%d %H:%M:%S")
        
    except ValueError:
        wib_now = get_wib_time()
        timestamp_str = wib_now.strftime("%Y-%m-%d %H:%M:%S")

    # --- EKSTRAKSI 4 SUDUT DARI JSON BARU ---
    try:
        tl = calib["p_top_left"]
        tr = calib["p_top_right"]
        br = calib["p_bottom_right"]
        bl = calib["p_bottom_left"]
        
        # Karena di JSON baru tidak ada setting canny, kita berikan default fallback
        t1 = calib.get("canny_t1", 50)
        t2 = calib.get("canny_t2", 150)
    except KeyError as e:
        print(f"Error: Calibration key {e} missing.")
        return None

    corners = np.array([tl, tr, br, bl], dtype=np.float32)

    # Menghitung Lebar & Tinggi Papan Dinamis berdasarkan titik sudut
    width_top = np.linalg.norm(corners[1] - corners[0])
    width_bottom = np.linalg.norm(corners[2] - corners[3])
    roi_w = int(max(width_top, width_bottom))

    height_left = np.linalg.norm(corners[3] - corners[0])
    height_right = np.linalg.norm(corners[2] - corners[1])
    roi_h = int(max(height_left, height_right))

    # Jika ukurannya 0, skip frame ini
    if roi_w == 0 or roi_h == 0:
        return None

    # --- PROSES DETEKSI LEVEL AIR ---    
    dst_pts = np.array([[0, 0], [roi_w - 1, 0], [roi_w - 1, roi_h - 1], [0, roi_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners, dst_pts)
    warped_img = cv2.warpPerspective(frame, M, (roi_w, roi_h))

    # 1. Grayscale
    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    
    # 2. CLAHE (tingkatkan kontras)
    clahe = cv2.createCLAHE(clipLimit=0.5, tileGridSize=(5, 5))
    clahe_img = clahe.apply(gray)
    
    # 3. Blur
    blur = cv2.GaussianBlur(clahe_img, (5, 5), 0)
    
    # 4. Canny
    edges = cv2.Canny(blur, t1, t2)
    
    # Hitung jumlah piksel putih (edge) per baris. 
    # Dibagi 255 agar angkanya menjadi jumlah piksel (1 piksel edge = bernilai 255)
    row_sum = np.sum(edges, axis=1) / 255 
    
    # Default ketinggian ada di dasar (roi_h)
    water_px_warped = roi_h 
    
    # ==========================================
    # LOGIKA BARU: SCAN DARI BAWAH KE ATAS
    # ==========================================
    # Tentukan batas ambang (threshold). 
    # Asumsikan sebuah garis dianggap valid jika panjangnya minimal 20% dari lebar papan
    threshold_edge = roi_w * 0.20 
    
    # Looping dari index paling bawah (roi_h - 1) mundur ke atas (0)
    for y in range(roi_h - 1, -1, -1):
        if row_sum[y] > threshold_edge:
            water_px_warped = y
            break # Berhenti di garis pertama yang ditemukan dari bawah

    # Lanjut ke konversi meter...
    level_max_m = 1.9
    level_min_m = 0.1
    water_m = map_value(water_px_warped, roi_h, 0, level_min_m, level_max_m)
    water_m = max(level_min_m, min(level_max_m, water_m))
    status_level = get_status(water_m)

    # ==========================================
    # --- VISUALISASI GAMBAR ---
    # ==========================================
    output_img = frame.copy()
    
    # Gambar Polygon 4 Sudut Papan
    cv2.polylines(output_img, [corners.astype(int)], True, (255, 0, 0), 2)
    
    # Kalkulasi Garis Batas Air di gambar Original (Inverse dari Warp)
    ratio = water_px_warped / roi_h
    left_start, left_end = corners[0], corners[3]
    wl_left = left_start + (left_end - left_start) * ratio
    right_start, right_end = corners[1], corners[2]
    wl_right = right_start + (right_end - right_start) * ratio
    
    box_color = (0, 255, 0)
    if status_level == "WASPADA": box_color = (0, 165, 255)
    if status_level == "EVAKUASI": box_color = (0, 0, 255)
    
    # Gambar Garis Level Air
    cv2.line(output_img,
         tuple(wl_left.astype(int)),
         tuple(wl_right.astype(int)),
         box_color, 3)
    
    info_text = f"Lvl: {water_m:.2f}m | {status_level}"
    cv2.putText(output_img, info_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, box_color, 2, cv2.LINE_AA)
    cv2.putText(output_img, timestamp_str, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Simpan Gambar ke folder
    result_filename = "res_" + filename
    os.makedirs(IMAGE_OUTPUT_FOLDER, exist_ok=True)
    save_path = os.path.join(IMAGE_OUTPUT_FOLDER, result_filename)
    cv2.imwrite(save_path, output_img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    # ==========================================

    return {
        "timestamp": timestamp_str,
        "filename": filename,
        "level_meter": round(water_m, 3),
        "status": status_level
    }

# --- MAIN ENGINE (BATCH PROCESS) ---
if __name__ == "__main__":
    print("--- MEMULAI BATCH PROCESSING EKSTRAKSI CSV ---")
    
    config = load_calibration()
    
    if not os.path.exists(SOURCE_FOLDER):
        print(f"ERROR: Folder input '{SOURCE_FOLDER}' tidak ditemukan!")
        sys.exit()

    image_files = sorted(glob.glob(os.path.join(SOURCE_FOLDER, "*.jpg")))
    total_files = len(image_files)
    print(f"Ditemukan {total_files} file .jpg di '{SOURCE_FOLDER}'.")
    
    if total_files == 0:
        print("Selesai. Tidak ada yang perlu diproses.")
        sys.exit()

    results = []
    for i, file_path in enumerate(image_files, 1):
        data_row = process_image(file_path, config)
        if data_row:
            results.append(data_row)
        
        if i % 100 == 0 or i == total_files:
            print(f"Proses: {i}/{total_files} file...")

    if results:
        os.makedirs(os.path.dirname(CSV_OUTPUT), exist_ok=True)
        df_results = pd.DataFrame(results)
        df_results.to_csv(CSV_OUTPUT, index=False, mode='w')
        
        print(f"\n--- SELESAI ---")
        print(f"Berhasil mengekstrak {len(results)} baris data.")
        print(f"Data CSV telah disimpan ke: {CSV_OUTPUT}")
    else:
        print("\nTidak ada data valid yang bisa diekstrak.")