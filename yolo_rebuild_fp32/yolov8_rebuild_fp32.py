from ultralytics import YOLO

# 変換したいモデルをロード
model = YOLO('best.pt')

# TensorRT (.engine) 形式にエクスポート
# imgsz=640 は、モデルの学習時や推論時に使う画像サイズに合わせてください。
# half=True は、FP16 (半精度) を使い、大幅に高速化します。
# half=False は、FP32 (単精度) を使います。
print("TensorRT (FP32)へのエクスポートを開始します... (FP16より時間がかかります)")
model.export(format='engine', imgsz=640, half=False) 
print("best_fp32.engine ファイルが作成されました。")
