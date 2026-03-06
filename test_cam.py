import cv2
from ultralytics import YOLO
import time

# --- 設定 ---
# メインスクリプトと同じモデルパスを指定してください
MODEL_PATH = 'best.pt' 

# ---

print("YOLOモデルとカメラのテストを開始します...")
print(f"モデルをロード中: {MODEL_PATH}")

try:
    model = YOLO(MODEL_PATH)
    print("モデルのロードに成功しました。")
    print(f"クラス名: {model.names}")
except Exception as e:
    print(f"モデルのロードに失敗しました: {e}")
    exit()

print("カメラを初期化中 (Index 0)...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("エラー: カメラを開けませんでした。")
    print("GStreamerのパイプラインやカメラのインデックスを確認してください。")
    exit()

print("カメラの初期化に成功しました。")
print("推論を開始します ('q'キーで終了)...")

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("フレームの取得に失敗しました。")
        break

    # YOLOで推論
    results = model(frame, verbose=False)

    # 結果を描画 (YOLOv8の .plot() を使うと簡単です)
    annotated_frame = results[0].plot()

    # FPSを計算して表示
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 画面に表示
    cv2.imshow('YOLO Camera Test', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("テストを終了します。")
cap.release()
cv2.destroyAllWindows()
