import cv2
from deepface import DeepFace
import pandas as pd
import os
import sys

# ✅ pastikan konsol bisa print unicode / emoji di Windows
sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = "dataset"
MODEL = "SFace"          # model cepat & akurat
DET = "opencv"           # coba pakai opencv dulu, lebih stabil
METRIC = "cosine"        # metrik kemiripan

# Fungsi cari wajah paling mirip dari database
def find_best_match(frame_bgr):
    try:
        df: pd.DataFrame = DeepFace.find(
            img_path=frame_bgr,
            db_path=DB_PATH,
            model_name=MODEL,
            detector_backend=DET,
            distance_metric=METRIC,
            enforce_detection=False,   # jangan paksa deteksi
            silent=True
        )
        if isinstance(df, list):  # DeepFace versi baru return list
            df = df[0]

        # 🔍 Debug: tampilkan isi DataFrame hasil pencarian
        print("DEBUG DF:", df)

        if df is None or len(df) == 0:
            return None, None
        row = df.iloc[0]
        # Ambil nama folder (orangnya)
        name = os.path.basename(os.path.dirname(row['identity']))
        return name, float(row['distance'])
    except Exception as e:
        print("ERROR in find_best_match:", e)
        return None, None

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Cari identitas wajah
    name, dist = find_best_match(frame)
    text = "Unknown"
    if name is not None and dist < 0.45:   # threshold dilonggarkan
        text = f"{name} ({dist:.3f})"

    # Tampilkan di layar
    cv2.putText(frame, text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
cv2.destroyAllWindows()
