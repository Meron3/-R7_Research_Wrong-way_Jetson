import cv2
from ultralytics import YOLO
import time
import datetime
import json
import requests
import threading
from gpsd import connect, get_current
import numpy as np
import io

# --- ユーザー設定 ---
MODEL_PATH = 'best.engine'
#MODEL_PATH = 'best_fp16_320p.engine'
SERVER_URL_EVENT = "http://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0
# ---

# --- グローバル変数 ---
latest_gps_packet = None
latest_tracking_results = None
stop_thread_flag = False
latest_fps = 0.0
latest_frame = None       # ★ カメラの最新フレームを保持する変数
frame_lock = threading.Lock() # ★ フレームアクセス用のロック
# ---

# --- 1. GPSスレッド --- (変更なし)
def gps_thread_worker():
    global latest_gps_packet, stop_thread_flag
    print("[GPS Thread] gpsd サービスに接続します...")
    try:
        connect()
        print("[GPS Thread] 接続成功。データ受信待機中...")
        while not stop_thread_flag:
            packet = get_current()
            if packet.mode >= 2:
                latest_gps_packet = packet
            time.sleep(0.1)
    except Exception as e:
        print(f"[GPS Thread] エラー: {e}")
    print("[GPS Thread] 終了します。")

# --- 2. フルログ送信スレッド --- (変更なし)
def full_log_thread_worker():
    global latest_gps_packet, latest_tracking_results, latest_fps, stop_thread_flag
    print("[Log Thread] フルログ送信スレッドを開始します。")
    
    while not stop_thread_flag:
        try:
            time.sleep(FULL_LOG_INTERVAL_SEC)
            
            if latest_gps_packet is None or latest_tracking_results is None:
                continue
            
            master_timestamp = datetime.datetime.now().isoformat()
            gnss_payload = json.dumps(latest_gps_packet.__dict__)
            tracking_payload = latest_tracking_results[0].to_json()
            
            payload = {
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}"
            }
            
            print("\n[Log Thread] --- Sending Full Log Data (To Server & Terminal) ---")
            print(f"Timestamp: {master_timestamp}")
            print(f"FPS: {latest_fps:.2f}")
            print(f"GNSS Data: {gnss_payload}")
            print(f"Tracking Data: {tracking_payload}")
            print("----------------------------------------------------------")
            
            response = requests.post(SERVER_URL_FULL_LOG, data=payload, timeout=1.0)

        except requests.exceptions.Timeout:
            print("[Log Thread] フルログ送信がタイムアウトしました。")
        except requests.exceptions.RequestException as e:
            print(f"[Log Thread] フルログ送信エラー: {e}")
        except Exception as e:
            print(f"[Log Thread] ログスレッドで予期せぬエラー: {e}")
            
    print("[Log Thread] 終了します。")


# ★★★ 変更点 1: イベント送信処理を別スレッド化 ★★★

# 実際の送信処理（重い処理）を行う関数
def submit_event_thread(frame, event_summary, gps_packet, current_fps):
    try:
        print(f"[Event Thread] 送信処理を開始... (概要: {event_summary})")
        timestamp = datetime.datetime.now().isoformat()
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'

        event_data = {
            'timestamp': timestamp,
            'latitude': lat,
            'longitude': lon,
            'yolo_result': event_summary,
            'fps': f"{current_fps:.2f}"
        }
        
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            print("[Event Thread] 画像のエンコードに失敗しました。")
            return

        image_bytes = io.BytesIO(buffer)
        event_files = {
            'detection_image': ('detection.jpg', image_bytes, 'image/jpeg')
        }

        print("[Event Thread] --- Sending Event Data (To Server & Terminal) ---")
        print(json.dumps(event_data, indent=2))
        print(f"[Event Thread] Image Size (bytes): {image_bytes.getbuffer().nbytes}")
        print("-----------------------------------------------------")
        
        response = requests.post(SERVER_URL_EVENT, data=event_data, files=event_files, timeout=5.0)
        
        try:
            print(f"[Event Thread] 送信完了: {response.json()}")
        except json.JSONDecodeError:
            print(f"[Event Thread] 送信成功。ただしサーバー応答がJSONではありません (PHPエラーの可能性あり):")
            print(f"Response Status: {response.status_code}")
            print(f"Response Text: {response.text}")
            
        print(f"[Event Thread] 処理終了 ------------------------")

    except requests.exceptions.RequestException as e:
        print(f"[Event Thread] 逆走イベントの送信に失敗: {e}")
    except Exception as e:
        print(f"[Event Thread] イベント処理中に予期せぬエラー: {e}")

# メインスレッドから呼び出されるラッパー関数（スレッドを起動するだけ）
def handle_wrong_way_event(frame, event_summary, gps_packet, current_fps):
    print(f"--- 逆走イベント検出！ 概要: {event_summary} ---")
    print(f"[Event] 送信スレッドをバックグラウンドで開始します...")
    
    # 送信処理を別スレッドで実行し、メインループをブロックしない
    event_thread = threading.Thread(
        target=submit_event_thread, 
        # ★ フレームはコピーして渡す (重要)
        args=(frame.copy(), event_summary, gps_packet, current_fps), 
        daemon=True # メインスレッドが終了したら一緒に終了
    )
    event_thread.start()


# ★★★ 変更点 2: カメラ読み込みを別スレッド化 ★★★
def camera_thread_worker(cap):
    global latest_frame, frame_lock, stop_thread_flag
    print("[Camera Thread] カメラキャプチャスレッドを開始します。")
    
    while not stop_thread_flag:
        ret, frame = cap.read()
        if not ret:
            print("[Camera Thread] フレームの取得に失敗しました。")
            time.sleep(0.1) # エラー時にビジーウェイトしない
            continue
        
        # ロックをかけて最新フレームを更新
        with frame_lock:
            latest_frame = frame
            
    print("[Camera Thread] 終了します。")


# --- 4. メイン処理 ---
def main():
    # ★ グローバル変数の宣言を追加
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps, latest_frame, frame_lock
    
    gps_thread = threading.Thread(target=gps_thread_worker, daemon=True)
    gps_thread.start()
    
    log_thread = threading.Thread(target=full_log_thread_worker, daemon=True)
    log_thread.start()
    
    print("[Main] YOLOモデルをロード中...")
    try:
        model = YOLO(MODEL_PATH, task='detect')
        print("[Main] モデルのロード成功。")
    except Exception as e:
        print(f"[Main] モデルのロードに失敗: {e}")
        stop_thread_flag = True
        return

    print(f"[Main] カメラを初期化中 ({CAMERA_WIDTH}x{CAMERA_HEIGHT} @ {CAMERA_FPS} FPS)...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    
    if not cap.isOpened():
        print("[Main] エラー: カメラを開けませんでした。")
        stop_thread_flag = True
        return
    
    print(f"[Main] カメラ設定値: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)} @ {cap.get(cv2.CAP_PROP_FPS)} FPS")
    
    # ★★★ カメラキャプチャスレッドを開始 ★★★
    cam_thread = threading.Thread(target=camera_thread_worker, args=(cap,), daemon=True)
    cam_thread.start()
    
    print("[Main] 推論ループを開始します ('q'キーで終了)...")
    
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    prev_time = time.time()
    fps_avg = 0.0
    
    try:
        while True:
            # ★★★ フレームをグローバル変数から取得 ★★★
            with frame_lock:
                if latest_frame is None:
                    # まだ最初のフレームが来ていない
                    print("[Main] カメラの最初のフレームを待機中...")
                    time.sleep(0.1)
                    continue
                # フレームをコピーしてロックをすぐ解放する
                frame = latest_frame.copy()
            
            # --- ここから下はコピーした 'frame' を使う ---
            
            results = model.track(frame, persist=True, verbose=False)
            
            # FPSの計算と更新
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
            latest_fps = fps_avg # グローバル変数を更新
            
            latest_tracking_results = results
            annotated_frame = results[0].plot()
            
            cv2.putText(annotated_frame, f"FPS: {fps_avg:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # イベント検出
            if results[0].boxes.id is not None:
                for box in results[0].boxes:
                    if int(box.cls) == APPROACHING_CLASS_ID:
                        track_id = int(box.id)
                        
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Approaching detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                            
                            if latest_gps_packet:
                                # ★ 'frame' (推論に使ったフレーム) を渡す
                                handle_wrong_way_event(frame, summary, latest_gps_packet, fps_avg)
                            else:
                                print("[Event] GPS Fixがまだないため、イベント送信をスキップします。")
            
            cv2.imshow('YOLOv8 Tracker', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n[Main] 終了シグナルを受信しました。")
    finally:
        print("[Main] クリーンアップ処理を開始します。")
        stop_thread_flag = True # すべてのバックグラウンドスレッドに終了を通知
        
        # ★ 各スレッドの終了を待つ
        if 'gps_thread' in locals() and gps_thread.is_alive():
            gps_thread.join(timeout=1.0)
        if 'log_thread' in locals() and log_thread.is_alive():
            log_thread.join(timeout=2.0)
        if 'cam_thread' in locals() and cam_thread.is_alive():
            cam_thread.join(timeout=1.0)
            
        cap.release()
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
