import cv2
from ultralytics import YOLO
import time
import numpy as np # NumPyの競合解決の確認用

# --- 設定 ---
# 高速な TensorRT エンジンモデルを指定
MODEL_PATH = 'best.engine'
# ---

print(f"NumPy version: {np.__version__}")
print("YOLOモデルとカメラのテストを開始します...")
print(f"モデルをロード中: {MODEL_PATH}")

try:
    # device=0 を指定してGPUで実行
    model = YOLO(MODEL_PATH, task='detect')
    print("モデルのロードに成功しました。")
except Exception as e:
    print(f"モデルのロードに失敗しました: {e}")
    exit()

# --- GStreamer パイプライン (複雑なので削除) ---
# --- シンプルな方法に変更 ---

print("カメラを初期化中 (Index 0)...")
# GStreamerの代わりに、インデックス(0)でカメラを開く
cap = cv2.VideoCapture(0) 

if not cap.isOpened():
    print("エラー: カメラを開けませんでした。")
    print("カメラがPCに接続されているか、インデックス(0)が正しいか確認してください。")
    exit()

print("カメラの初期化に成功しました。")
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
    fps = 1.0 / (curr_time - prev_time)
    prev_time = curr_time
    fps_avg = (fps_avg * 0.9) + (fps * 0.1) # 90%の過去の平均 + 10%の現在のFPS
    
    cv2.putText(annotated_frame, f"FPS: {fps_avg:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 画面に表示
    cv2.imshow('YOLO TensorRT Test', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("テストを終了します。")
cap.release()
cv2.destroyAllWindows()
