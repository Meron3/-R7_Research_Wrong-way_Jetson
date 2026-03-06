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
MODEL_PATH = 'best_fp16_320p.engine'
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0

# 高速化オプション
HEADLESS = False 
# ★★★ まず 320 を試してください ★★★
IMGSZ = 320 
# ★★★
# ---

# --- グローバル変数 ---
latest_gps_packet = None
latest_tracking_results = None # ログスレッド用
stop_thread_flag = False
latest_fps = 0.0 # 推論FPS
latest_frame = None
frame_lock = threading.Lock()

# ★★★ 新しいグローバル変数: 推論結果用 ★★★
latest_inference_results = None # Mainスレッドの描画用
results_lock = threading.Lock()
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
            # latest_tracking_results は Inference Thread が更新する
            tracking_payload = latest_tracking_results[0].to_json() 
            
            payload = {
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}" # 推論FPS
            }
            
            print("\n[Log Thread] --- Sending Full Log Data (To Server & Terminal) ---")
            print(f"Timestamp: {master_timestamp}")
            print(f"Inference FPS: {latest_fps:.2f}") # これは推論FPS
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


# --- 3. イベント送信スレッド (変更なし) ---
def submit_event_thread(frame, event_summary, gps_packet, current_fps):
    try:
        print(f"[Event Thread] 送信処理を開始... (概要: {event_summary})")
        timestamp = datetime.datetime.now().isoformat()
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'
        event_data = {
            'timestamp': timestamp, 'latitude': lat, 'longitude': lon,
            'yolo_result': event_summary, 'fps': f"{current_fps:.2f}"
        }
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            print("[Event Thread] 画像のエンコードに失敗しました。")
            return
        image_bytes = io.BytesIO(buffer)
        event_files = {'detection_image': ('detection.jpg', image_bytes, 'image/jpeg')}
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

def handle_wrong_way_event(frame, event_summary, gps_packet, current_fps):
    print(f"--- 逆走イベント検出！ 概要: {event_summary} ---")
    print(f"[Event] 送信スレッドをバックグラウンドで開始します...")
    event_thread = threading.Thread(
        target=submit_event_thread, 
        args=(frame.copy(), event_summary, gps_packet, current_fps), 
        daemon=True
    )
    event_thread.start()


# --- 4. カメラ読み込みスレッド (変更なし) ---
def camera_thread_worker(device_id, width, height, fps):
    global latest_frame, frame_lock, stop_thread_flag
    print("[Camera Thread] カメラキャプチャスレッドを開始します。")
    
    cap = cv2.VideoCapture(device_id) 
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    if not cap.isOpened():
        print("[Camera Thread] エラー: スレッド内でカメラを開けませんでした。")
        stop_thread_flag = True
        return

    print(f"[Camera Thread] スレッド内でカメラを開きました (設定値: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)})")

    while not stop_thread_flag:
        ret, frame = cap.read()
        if not ret:
            print("[Camera Thread] フレームの取得に失敗しました。")
            time.sleep(0.01)
            continue
        
        with frame_lock:
            latest_frame = frame
            
    cap.release()
    print("[Camera Thread] カメラをリリースして終了します。")

# (ファイル上部、他の関数 ... は変更なし)

# ★★★ 変更点 1: 推論スレッドを修正 ★★★
# (引数に model_path_arg を追加し、スレッド内でモデルをロードする)
def inference_thread_worker(model_path_arg, approaching_class_id):
    global latest_frame, frame_lock, latest_inference_results, results_lock
    global latest_tracking_results, latest_fps, latest_gps_packet, stop_thread_flag

    print("[Inference Thread] 推論スレッドを開始します。")

    # ★★★ ここでモデルをロードする ★★★
    print(f"[Inference Thread] YOLOモデルをロード中... (Path: {model_path_arg})")
    try:
        model = YOLO(model_path_arg, task='detect')
        print("[Inference Thread] モデルのロード成功。")
    except Exception as e:
        print(f"[Inference Thread] モデルのロードに失敗: {e}")
        stop_thread_flag = True # 他のスレッドに終了を通知
        return
    # ★★★ モデルロードここまで ★★★

    detected_event_ids = set() 
    
    prev_time = time.time()
    fps_avg = 0.0

    while not stop_thread_flag:
        with frame_lock:
            if latest_frame is None:
                time.sleep(0.01) # まだフレームがない
                continue
            frame_for_inference = latest_frame.copy()
        
        # --- 推論実行 (スレッド内でロードした model を使用) ---
        results = model.track(frame_for_inference, persist=True, verbose=False, imgsz=IMGSZ)
        
        # --- FPS計算 ---
        curr_time = time.time()
        fps_now = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time
        fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
        latest_fps = fps_avg 
        
        # --- グローバル変数の更新 ---
        with results_lock:
            latest_inference_results = results[0] 
        
        latest_tracking_results = results 

        # --- イベント検出 ---
        if results[0].boxes.id is not None:
            for box in results[0].boxes:
                if int(box.cls) == approaching_class_id:
                    track_id = int(box.id)
                    
                    if track_id not in detected_event_ids:
                        detected_event_ids.add(track_id)
                        summary = f"Approaching detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                        
                        if latest_gps_packet:
                            handle_wrong_way_event(frame_for_inference, summary, latest_gps_packet, fps_avg)
                        else:
                            print("[Inference Thread] GPS Fixがまだないため、イベント送信をスキップします。")
                            
    print("[Inference Thread] 終了します。")


# ★★★ 変更点 2: main関数を修正 ★★★
# (model のロード処理を削除し、inf_thread に MODEL_PATH を渡す)
def main():
    global stop_thread_flag, latest_frame, frame_lock, latest_inference_results, results_lock
    
    # --- スレッドの準備 ---
    gps_thread = threading.Thread(target=gps_thread_worker, daemon=True)
    log_thread = threading.Thread(target=full_log_thread_worker, daemon=True)
    cam_thread = threading.Thread(
        target=camera_thread_worker, 
        args=(0, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS), 
        daemon=True
    )

    # ★★★ main関数からモデルロード処理を削除 ★★★
    # (print, try...except, model=YOLO(...) を削除)

    APPROACHING_CLASS_ID = 0 # 検出クラスID
    
    # ★★★ 推論スレッドの準備 (model オブジェクトではなく MODEL_PATH を渡す) ★★★
    inf_thread = threading.Thread(
        target=inference_thread_worker, 
        args=(MODEL_PATH, APPROACHING_CLASS_ID), # model -> MODEL_PATH
        daemon=True
    )
    
    # --- スレッドの開始 ---
    gps_thread.start()
    log_thread.start()
    cam_thread.start()
    inf_thread.start() # 推論スレッドを開始
    
    print(f"[Main] 表示ループを開始します (IMGSZ: {IMGSZ}, HEADLESS: {HEADLESS})")
    print("'q'キーで終了...")
    
    display_fps_avg = 0.0
    prev_display_time = time.time()

    try:
        while True:
            if stop_thread_flag:
                print("[Main] 停止フラグを検出。ループを終了します。")
                break
                
            with frame_lock:
                if latest_frame is None:
                    print("[Main] カメラの最初のフレームを待機中...")
                    time.sleep(0.1)
                    continue
                display_frame = latest_frame.copy()
            
            with results_lock:
                current_results = latest_inference_results
            
            curr_display_time = time.time()
            display_fps = 1.0 / (curr_display_time - prev_display_time + 1e-9)
            prev_display_time = curr_display_time
            display_fps_avg = (display_fps_avg * 0.9) + (display_fps * 0.1)

            if not HEADLESS:
                annotated_frame = display_frame 
                
                if current_results is not None:
                    annotated_frame = current_results.plot(img=display_frame) 
                
                cv2.putText(annotated_frame, f"Display FPS: {display_fps_avg:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Inference FPS: {latest_fps:.2f}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

                cv2.imshow('YOLOv8 Tracker', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            else:
                time.sleep(0.01) 
            
    except KeyboardInterrupt:
        print("\n[Main] 終了シグナル (Ctrl+C) を受信しました。")
    finally:
        print("[Main] クリーンアップ処理を開始します。")
        stop_thread_flag = True
        
        gps_thread.join(timeout=1.0)
        log_thread.join(timeout=2.0)
        cam_thread.join(timeout=1.0)
        inf_thread.join(timeout=2.0) 
            
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
