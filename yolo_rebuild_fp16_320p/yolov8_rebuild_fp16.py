from ultralytics import YOLO

# 変換したいモデルをロード
model = YOLO('best.pt')

# TensorRT (.engine) 形式にエクスポート
# imgsz=640 は、モデルの学習時や推論時に使う画像サイズに合わせてください。
# half=True は、FP16 (半精度) を使い、大幅に高速化します。
print("TensorRTへのエクスポートを開始します... (数分かかることがあります)")
model.export(format='engine', imgsz=320, half=True) 
print("best.engine ファイルが作成されました。")
