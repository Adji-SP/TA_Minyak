import os
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

# =====================================================
# 1. KONFIGURASI UMUM
# =====================================================

crop_x = 150
crop_y = 150

# Logitech C922
camera_index = 0

# Pengaturan capture otomatis (ubah angka ini sesuai kebutuhan)
AUTO_CAPTURE_COUNT = 25         # Jumlah gambar setiap batch otomatis
AUTO_CAPTURE_INTERVAL = 1.0      # Jeda antargambar dalam detik
# AUTO_START = True               # False: mulai dengan tombol S
# AUTO_START_DELAY = 5.0          # Waktu persiapan setelah preview muncul

# Lokasi penyimpanan sesuai direktori conversion.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# 2. MEMBUAT FOLDER DATA
# =====================================================

def create_data_folder():

    datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    folder_name = f"data_{datetime_str}"

    folder_path = os.path.join(BASE_DIR, folder_name)

    os.makedirs(folder_path, exist_ok=True)

    print("\n===================================")
    print("FOLDER DATA")
    print("===================================")
    print(f"Nama Folder : {folder_name}")
    print(f"Lokasi      : {folder_path}")

    return folder_path

# =====================================================
# 3. SETUP KAMERA LOGITECH C922
# =====================================================

def setup_camera():

    is_windows = os.name == "nt"
    backend = cv2.CAP_DSHOW if is_windows else cv2.CAP_V4L2
    cam = cv2.VideoCapture(camera_index, backend)

    if not cam.isOpened():
        raise RuntimeError(
            "Kamera tidak dapat dibuka! Periksa koneksi kamera."
        )

    # Format kamera
    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    # Resolusi kamera
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    # DirectShow and V4L2 use different exposure scales. Keep the camera's
    # current V4L2 exposure settings.
    if is_windows:
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cam.set(cv2.CAP_PROP_EXPOSURE, -6)

    # Gain
    cam.set(cv2.CAP_PROP_GAIN, 15)

    # White balance
    cam.set(cv2.CAP_PROP_AUTO_WB, 0)
    cam.set(cv2.CAP_PROP_WB_TEMPERATURE, 6500)

    # Fokus manual
    cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cam.set(cv2.CAP_PROP_FOCUS, 30)

    # Buffer
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Warm-up kamera
    for _ in range(20):
        cam.read()

    width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("\n===================================")
    print("KAMERA BERHASIL DIAKTIFKAN")
    print("===================================")
    print(f"Camera Index : {camera_index}")
    print(f"Backend      : {cam.getBackendName()}")
    print(f"Resolusi     : {width} x {height}")

    return cam

# =====================================================
# 4. REGION OF INTEREST (ROI)
# =====================================================

def get_roi(frame):

    h, w, _ = frame.shape

    start_x = (w - crop_x) // 2
    start_y = (h - crop_y) // 2

    roi = frame[
        start_y:start_y + crop_y,
        start_x:start_x + crop_x
    ]

    return roi, start_x, start_y

# =====================================================
# 5. PERHITUNGAN MEAN RGB
# =====================================================

def color_stats(img_bgr):

    img_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )

    r = np.mean(img_rgb[:, :, 0])
    g = np.mean(img_rgb[:, :, 1])
    b = np.mean(img_rgb[:, :, 2])

    return int(round(r)), int(round(g)), int(round(b))

# =====================================================
# 6. KONVERSI RGB KE CIELAB
# =====================================================

def rgb_to_cielab(r, g, b):

    """
    Konversi mean sRGB (0-255)
    menjadi CIELAB D65 standar.
    """

    rgb = np.clip(
        np.array([r, g, b], dtype=np.float64) / 255.0,
        0.0,
        1.0
    )

    # Linear RGB
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4
    )

    # RGB ke XYZ
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])

    X, Y, Z = (matrix @ linear) * 100.0

    # White point D65
    xyz_normal = np.array([
        X / 95.047,
        Y / 100.0,
        Z / 108.883
    ])

    delta = 6.0 / 29.0

    fxyz = np.where(
        xyz_normal > delta**3,
        np.cbrt(xyz_normal),
        xyz_normal / (3.0 * delta**2) + 4.0 / 29.0
    )

    fx, fy, fz = fxyz

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_lab = 200.0 * (fy - fz)

    return float(L), float(a), float(b_lab)

# =====================================================
# 7. PERHITUNGAN SHARPNESS
# =====================================================

def frame_sharpness(img_bgr):

    gray = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2GRAY
    )

    return float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

# =====================================================
# 8. SIMPAN GAMBAR DAN DATA
# =====================================================

def save_capture(folder_name, img_counter, roi, captured_at):

    timestamp = captured_at.isoformat(sep=" ", timespec="milliseconds")

    img_filename = f"{img_counter}.png"

    img_path = os.path.join(
        folder_name,
        img_filename
    )

    ok = cv2.imwrite(img_path, roi)

    if not ok:
        raise IOError(
            f"Gagal menyimpan gambar: {img_path}"
        )

    # Mean RGB
    r, g, b = color_stats(roi)

    # Konversi CIELAB
    L, a, b_lab = rgb_to_cielab(r, g, b)

    return {
        "Gambar": img_filename,
        "Timestamp": timestamp,
        "R_mentah": r,
        "G_mentah": g,
        "B_mentah": b,
        "L_star": L,
        "a_star": a,
        "b_star": b_lab
    }

# =====================================================
# 9. SIMPAN HASIL DATA KE CSV
# =====================================================

def finalize_results(folder_name, records):

    if not records:
        print("\nTidak ada gambar yang diambil.")
        return

    df = pd.DataFrame(records)

    # Perhitungan mean dan standar deviasi
    for col, avg_col, sd_col in [
        ("R_mentah", "Mean_R", "SD_R"),
        ("G_mentah", "Mean_G", "SD_G"),
        ("B_mentah", "Mean_B", "SD_B"),
        ("L_star", "Mean_L", "SD_L"),
        ("a_star", "Mean_a", "SD_a"),
        ("b_star", "Mean_b", "SD_b")
    ]:

        df[avg_col] = df[col].mean()

        df[sd_col] = (
            df[col].std(ddof=1)
            if len(df) > 1
            else 0.0
        )

    csv_name = os.path.join(
        folder_name,
        "hasil_data.csv"
    )

    # Pastikan Timestamp berada tepat setelah nama gambar.
    cols = ["Gambar", "Timestamp"]
    df = df[cols + [c for c in df.columns if c not in cols]]
    df.to_csv(csv_name, index=False, encoding="utf-8-sig")

    # Simpan juga file Excel; Timestamp ditulis sebagai teks agar utuh.
    excel_name = os.path.join(folder_name, "hasil_data.xlsx")
    try:
        with pd.ExcelWriter(excel_name, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Data")
            ws = writer.sheets["Data"]
            ws.column_dimensions["B"].width = 28
            for cell in ws["B"][1:]:
                cell.number_format = "@"
            ws.freeze_panes = "C2"
        print(f"Excel  : {excel_name}")
    except (ImportError, PermissionError) as exc:
        print(f"Excel gagal disimpan: {exc}. CSV tetap tersimpan.")
    print("Kolom CSV:", ", ".join(df.columns))

    print("\n===================================")
    print("HASIL PENGAMBILAN DATA")
    print("===================================")

    print("Jumlah Gambar :", len(records))

    print(
        f"Rata-Rata RGB : "
        f"R={df['Mean_R'].iloc[0]:.3f}, "
        f"G={df['Mean_G'].iloc[0]:.3f}, "
        f"B={df['Mean_B'].iloc[0]:.3f}"
    )

    print(
        f"Standar Dev RGB : "
        f"SD_R={df['SD_R'].iloc[0]:.4f}, "
        f"SD_G={df['SD_G'].iloc[0]:.4f}, "
        f"SD_B={df['SD_B'].iloc[0]:.4f}"
    )

    print(
        f"Rata-Rata LAB : "
        f"L*={df['Mean_L'].iloc[0]:.3f}, "
        f"a*={df['Mean_a'].iloc[0]:.3f}, "
        f"b*={df['Mean_b'].iloc[0]:.3f}"
    )

    print(
        f"Standar Dev LAB : "
        f"SD_L={df['SD_L'].iloc[0]:.4f}, "
        f"SD_a={df['SD_a'].iloc[0]:.4f}, "
        f"SD_b={df['SD_b'].iloc[0]:.4f}"
    )

    print("\nDATA BERHASIL DISIMPAN")
    print(f"Folder : {folder_name}")
    print(f"CSV    : {csv_name}")

# =====================================================
# 10. TRACKBAR FOKUS
# =====================================================

def on_focus_trackbar(val):
    pass

# =====================================================
# 11. TAMPILAN PREVIEW
# =====================================================

def draw_preview(frame, roi, start_x, start_y, sharp, focus):

    preview = frame.copy()

    # Kotak ROI
    cv2.rectangle(
        preview,
        (start_x, start_y),
        (start_x + crop_x, start_y + crop_y),
        (0, 255, 0),
        2
    )

    r, g, b = color_stats(roi)

    L, a, b_lab = rgb_to_cielab(r, g, b)

    # Nilai RGB
    cv2.putText(
        preview,
        f"R:{r} G:{g} B:{b}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Nilai CIELAB
    cv2.putText(
        preview,
        f"L*:{L:.2f} a*:{a:.2f} b*:{b_lab:.2f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Ketajaman dan fokus
    cv2.putText(
        preview,
        f"Sharp:{sharp:.1f} | Focus:{focus}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    return preview

# =====================================================
# 12. AUTOFOCUS SEKALI LALU DIKUNCI
# =====================================================

def lock_autofocus(cam, window_name):

    print("Mencari titik fokus otomatis...")

    cam.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    time.sleep(1.5)

    cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    locked_focus = int(
        cam.get(cv2.CAP_PROP_FOCUS)
    )

    locked_focus = max(
        0,
        min(250, locked_focus)
    )

    cv2.setTrackbarPos(
        "Focus (0-250)",
        window_name,
        locked_focus
    )

    print(f"Fokus dikunci di nilai: {locked_focus}")

# =====================================================
# 13. PENGAMBILAN GAMBAR MANUAL + OTOMATIS 25 KALI
# =====================================================

def capture_mode(folder_name):
    cam = setup_camera()

    records = []
    img_counter = 1
    last_saved_count = 0

    # Variabel untuk satu batch pengambilan otomatis
    auto_active = False
    auto_paused = False
    auto_counter = 0
    next_capture_time = 0.0
    locked_focus = 30

    window_name = "PENGAMBILAN DATA WARNA - MANUAL DAN OTOMATIS"
    roi_window = f"ROI ({crop_x}x{crop_y})"

    try:
        cv2.namedWindow(window_name)
        cv2.createTrackbar(
            "Focus (0-250)", window_name, 30, 250, on_focus_trackbar
        )

        print("\n===================================")
        print("PENGAMBILAN DATA WARNA")
        print("===================================")
        print("C = Ambil 1 gambar secara manual")
        print(f"S = Mulai capture otomatis {AUTO_CAPTURE_COUNT} gambar")
        print("P = Pause / lanjutkan capture otomatis")
        print("X = Batalkan batch otomatis (data yang terambil tetap disimpan)")
        print("A = Autofocus sekali (sebelum pengambilan otomatis)")
        print("Q = Selesai dan simpan CSV")
        print("Slider = Pengaturan fokus manual sebelum capture otomatis")
        print(f"Interval otomatis = {AUTO_CAPTURE_INTERVAL} detik")
        print("===================================\n")

#        if AUTO_START:
#            auto_active = True
#            next_capture_time = time.monotonic() + AUTO_START_DELAY
#            print(f"[AUTO] Mulai otomatis dalam {AUTO_START_DELAY} detik.")

        while True:
            # Fokus dikunci selama batch otomatis untuk konsistensi warna.
            if auto_active:
                current_focus = locked_focus
            else:
                current_focus = cv2.getTrackbarPos(
                    "Focus (0-250)", window_name
                )

            cam.set(cv2.CAP_PROP_FOCUS, current_focus)

            ret, frame = cam.read()
            captured_at = datetime.now()
            if not ret:
                print("Gagal membaca frame kamera.")
                break

            roi, start_x, start_y = get_roi(frame)
            if roi.size == 0:
                print("ROI kosong. Periksa resolusi kamera dan ukuran crop.")
                break

            sharp = frame_sharpness(roi)
            preview = draw_preview(
                frame, roi, start_x, start_y, sharp, current_focus
            )

            # Tampilkan status otomatis di layar preview.
            if auto_active:
                status = (
                    f"AUTO PAUSE {auto_counter}/{AUTO_CAPTURE_COUNT}"
                    if auto_paused else
                    f"AUTO RECORDING {auto_counter}/{AUTO_CAPTURE_COUNT}"
                )
                color = (0, 255, 255) if auto_paused else (0, 255, 0)
            else:
                status = f"READY | S: AUTO {AUTO_CAPTURE_COUNT} | C: MANUAL | Q: EXIT"
                color = (255, 255, 255)

            cv2.putText(
                preview, status, (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
            cv2.imshow(window_name, preview)
            cv2.imshow(roi_window, roi)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\nPengambilan data dihentikan oleh pengguna.")
                break

            elif key == ord('a'):
                if auto_active:
                    print("Selesaikan/batalkan batch otomatis sebelum autofocus.")
                else:
                    lock_autofocus(cam, window_name)

            elif key == ord('c'):
                if auto_active:
                    print("Capture manual tidak tersedia selama batch otomatis.")
                else:
                    record = save_capture(folder_name, img_counter, roi, captured_at)
                    records.append(record)
                    print(
                        f"[MANUAL] Gambar {img_counter} tersimpan | "
                        f"{record['Timestamp']} | "
                        f"R={record['R_mentah']} G={record['G_mentah']} "
                        f"B={record['B_mentah']} | "
                        f"L*={record['L_star']:.2f} "
                        f"a*={record['a_star']:.2f} "
                        f"b*={record['b_star']:.2f} | "
                        f"Sharpness={sharp:.1f}"
                    )
                    img_counter += 1

            elif key == ord('s'):
                if auto_active:
                    print("Batch otomatis masih aktif. Tekan P untuk pause/lanjut.")
                else:
                    locked_focus = cv2.getTrackbarPos(
                        "Focus (0-250)", window_name
                    )
                    auto_counter = 0
                    auto_paused = False
                    auto_active = True
                    # Capture pertama dimulai setelah jeda yang ditentukan.
                    next_capture_time = time.monotonic() + AUTO_CAPTURE_INTERVAL
                    print(
                        f"\n[AUTO] Mulai {AUTO_CAPTURE_COUNT} gambar, "
                        f"interval {AUTO_CAPTURE_INTERVAL} detik; "
                        f"fokus dikunci pada {locked_focus}."
                    )

            elif key == ord('p'):
                if auto_active:
                    auto_paused = not auto_paused
                    if auto_paused:
                        print(f"[AUTO] Dijeda pada {auto_counter}/{AUTO_CAPTURE_COUNT}.")
                    else:
                        next_capture_time = time.monotonic() + AUTO_CAPTURE_INTERVAL
                        print(f"[AUTO] Dilanjutkan dari {auto_counter}/{AUTO_CAPTURE_COUNT}.")

            elif key == ord('x'):
                if auto_active:
                    auto_active = False
                    auto_paused = False
                    print(f"[AUTO] Batch dibatalkan pada {auto_counter}/{AUTO_CAPTURE_COUNT}.")
                    # Simpan CSV hasil parsial sekalipun batch dibatalkan.
                    finalize_results(folder_name, records)
                    last_saved_count = len(records)

            # Capture otomatis menggunakan frame ROI terbaru, tanpa time.sleep().
            # Ini membuat preview kamera dan tombol pause/quit tetap responsif.
            if auto_active and not auto_paused:
                now = time.monotonic()
                if now >= next_capture_time:
                    record = save_capture(folder_name, img_counter, roi, captured_at)
                    records.append(record)
                    auto_counter += 1

                    print(
                        f"[AUTO {auto_counter:03d}/{AUTO_CAPTURE_COUNT}] "
                        f"{record['Gambar']} | "
                        f"{record['Timestamp']} | "
                        f"R={record['R_mentah']} "
                        f"G={record['G_mentah']} "
                        f"B={record['B_mentah']} | "
                        f"L*={record['L_star']:.2f} "
                        f"a*={record['a_star']:.2f} "
                        f"b*={record['b_star']:.2f}"
                    )
                    img_counter += 1

                    if auto_counter >= AUTO_CAPTURE_COUNT:
                        auto_active = False
                        print(
                            f"\n[AUTO] SELESAI: {AUTO_CAPTURE_COUNT} gambar "
                            "dalam batch ini berhasil disimpan."
                        )
                        finalize_results(folder_name, records)
                        last_saved_count = len(records)
                        print("Tekan Q untuk keluar atau S untuk batch baru.")
                    else:
                        # Interval dihitung sejak capture yang terakhir berhasil.
                        next_capture_time = now + AUTO_CAPTURE_INTERVAL

    finally:
        cam.release()
        cv2.destroyAllWindows()

        # Simpan CSV juga saat dihentikan sebelum 25 gambar.
        # Jika tidak ada penambahan data, tidak perlu menulis ulang.
        if records and len(records) != last_saved_count:
            finalize_results(folder_name, records)
        elif not records:
            print("Tidak ada gambar yang diambil.")


# =====================================================
# 14. PROGRAM UTAMA
# =====================================================

if __name__ == "__main__":
    print("\n===================================")
    print("SISTEM PENGAMBILAN DATA WARNA")
    print("KAMERA LOGITECH C922")
    print("MODE MANUAL + OTOMATIS")
    print("===================================")

    folder_name = create_data_folder()
    capture_mode(folder_name)
