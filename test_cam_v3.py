import cv2
from ultralytics import YOLO
import time
import numpy as np

# --- 設定 ---
MODEL_PATH = 'best.engine'
# ---

print(f"NumPy version: {np.__version__}")
print("YOLOモデルとカメラのテストを開始します...")
print(f"モデルをロード中: {MODEL_PATH}")

try:
    model = YOLO(MODEL_PATH, task='detect')
    print("モデルのロードに成功しました。")
except Exception as e:
    print(f"モデルのロードに失敗しました: {e}")
    exit()

# --- カメラの初期化 ---
print("カメラを初期化中 (Index 0, 1080p @ 30 FPS, MJPGをリクエスト)...")
cap = cv2.VideoCapture(0) 

# --- v4l2-ctl の情報に基づき、1080p @ 30FPS設定をリクエスト ---

# 1. フォーマットを 'MJPG' に指定
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))

# 2. 解像度を 1920x1080 に指定
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

# 3. ターゲットのFPSを 30 に指定
cap.set(cv2.CAP_PROP_FPS, 30)
# -----------------------------------------------------------------

if not cap.isOpened():
    print("エラー: カメラを開けませんでした。")
    exit()

# 実際に設定された値を確認 (デバッグ用)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"カメラが実際に設定した値: {int(width)}x{int(height)} @ {fps} FPS")

# FourCCコードも確認 (MJPGになっていれば成功)
fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
print(f"実際に設定されたフォーマット: {fourcc_str}")

print("推論を開始します ('q'キーで終了)...")

prev_time = time.time()
fps_avg = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        print("フレームの取得に失敗しました。")
        break

    # YOLOで推論 (TensorRTエンジンを使用)
    results = model(frame, verbose=False)

    # 結果を描画
    annotated_frame = results[0].plot()

    # FPSを計算 (移動平均で安定化)
    curr_time = time.time()
    fps_now = 1.0 / (curr_time - prev_time + 1e-9) # ゼロ除算を防止
    prev_time = curr_time
    fps_avg = (fps_avg * 0.9) + (fps_now * 0.1) 
    
    cv2.putText(annotated_frame, f"FPS: {fps_avg:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 画面に表示
    cv2.imshow('YOLO TensorRT Test', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("テストを終了します。")
cap.release()
cv2.destroyAllWindows()
