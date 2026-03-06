import cv2
import time

# --- 設定 ---
# main_ver3-3.py と同じ設定値を使用します
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30 # カメラがこのFPSをサポートしているか確認してください
OUTPUT_FILENAME = "test_video.avi"
# ---

print("テストを開始します...")
print(f"設定: {CAMERA_WIDTH}x{CAMERA_HEIGHT} @ {CAMERA_FPS} FPS")
print(f"保存先: {OUTPUT_FILENAME}")

# 1. カメラを初期化
cap = cv2.VideoCapture(0) 
if not cap.isOpened():
    print("エラー: カメラを開けませんでした。")
    exit()

# 2. カメラのプロパティを設定
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

# 3. 実際のカメラ設定値を取得して表示
actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
actual_fps = cap.get(cv2.CAP_PROP_FPS)
print(f"カメラの実際の設定値: {actual_width}x{actual_height} @ {actual_fps} FPS")

# 4. 動画ライターを初期化 (XVIDコーデックを使用)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
video_out = cv2.VideoWriter(OUTPUT_FILENAME, fourcc, CAMERA_FPS, (int(actual_width), int(actual_height)))

if not video_out.isOpened():
    print("エラー: VideoWriter を初期化できませんでした。")
    print("コーデック('XVID')がシステムにインストールされているか確認してください。")
    cap.release()
    exit()

print("録画を開始します... 'q'キーを押すと終了します。")
print("ウィンドウに映像が表示されます。")

start_time = time.time()
frame_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("エラー: カメラからフレームを取得できませんでした。")
            break
        
        # 映像をファイルに書き込む
        video_out.write(frame)
        
        # 画面に表示
        cv2.imshow('Test Recording', frame)
        
        frame_count += 1
        
        # 'q'キーで終了
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("終了キーが押されました。")
            break
            
        # 約10秒間録画したら自動で停止（テスト用）
        if time.time() - start_time > 10:
            print("10秒経過したため、自動停止します。")
            break

except KeyboardInterrupt:
    print("Ctrl+C で停止しました。")

finally:
    # 5. 後処理
    print("クリーンアップ処理を実行します...")
    
    cap.release()
    video_out.release()
    cv2.destroyAllWindows()
    
    end_time = time.time()
    duration = end_time - start_time
    print(f"\n--- 結果 ---")
    print(f"録画時間: {duration:.2f} 秒")
    print(f"保存フレーム数: {frame_count}")
    if duration > 0:
        print(f"平均FPS: {frame_count / duration:.2f}")
    print(f"動画ファイル '{OUTPUT_FILENAME}' が保存されました。")
    print("このファイルが再生できるか確認してください。")
