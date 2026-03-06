# 2025年12月14日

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
import os
import queue
import csv

# --- ユーザー設定 ---
# MODEL_PATH = 'best.engine'
MODEL_PATH = 'best_v10n_2025-12-15.pt'
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"

# カメラ設定
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30

# ★ 追加設定: 通信量削減とローカル保存
UPLOAD_IMAGE_WIDTH = 480      # サーバ送信時の画像幅 (リサイズして通信量を減らす)
LOCAL_LOG_DIR = "local_logs"  # ローカルにログと画像を保存するフォルダ
LOCAL_LOG_FILE = "event_log.csv" # ローカル保存用CSVファイル名

FULL_LOG_INTERVAL_SEC = 1.0
VIDEO_SAVE_DIRECTORY = "videos" 

# 高速化オプション
HEADLESS = False 
IMGSZ = 640 
TRACKER_CONFIG = 'bytetrack.yaml'
# ---

# --- グローバル変数 ---
latest_gps_packet = None
latest_tracking_results = None
stop_thread_flag = False
latest_fps = 0.0
latest_frame = None
frame_lock = threading.Lock()
csv_lock = threading.Lock()
SCRIPT_SESSION_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
print(f"[Global] Script Session ID: {SCRIPT_SESSION_ID}")

# キューの定義
video_queue = queue.Queue()
display_queue = queue.Queue(maxsize=1)
# ---

# --- 1. GPSスレッド (★ 速度取得の修正) ---
def gps_thread_worker():
    global latest_gps_packet, stop_thread_flag
    print("[GPS Thread] gpsd サービスに接続します...")
    try:
        connect()
        print("[GPS Thread] 接続成功。データ受信待機中...")
        while not stop_thread_flag:
            packet = get_current()
            if packet.mode >= 2:
                # ★ 修正: 速度データの正規化処理
                # gpsdライブラリは速度を 'hspeed' (m/s) で持っていることが多いが、
                # PHP側は 'speed' を期待しているため、ここで変換して注入する
                current_speed = 0.0
                
                # hspeed (水平速度) があればそれを使用
                if hasattr(packet, 'hspeed') and packet.hspeed is not None:
                    current_speed = packet.hspeed
                # なければ speed 属性やメソッドを確認
                elif hasattr(packet, 'speed'):
                    if callable(packet.speed):
                         current_speed = packet.speed()
                    else:
                         current_speed = packet.speed
                
                # packetオブジェクトに 'speed' 属性を強制的にセット
                # これにより json.dumps(packet.__dict__) に 'speed' が含まれるようになる
                packet.speed = current_speed
                
                latest_gps_packet = packet
            time.sleep(0.1)
    except Exception as e:
        print(f"[GPS Thread] エラー: {e}")
    print("[GPS Thread] 終了します。")

# --- 2. フルログ送信スレッド ---
def full_log_thread_worker():
    global latest_gps_packet, latest_tracking_results, latest_fps, stop_thread_flag, SCRIPT_SESSION_ID
    print("[Log Thread] フルログ送信スレッドを開始します。")
    
    while not stop_thread_flag:
        try:
            time.sleep(FULL_LOG_INTERVAL_SEC)
            
            if latest_gps_packet is None or latest_tracking_results is None:
                continue
            
            master_timestamp = datetime.datetime.now().isoformat()
            
            # packet.__dict__ をダンプする際、GPSスレッドで追加した 'speed' も含まれる
            gnss_payload = json.dumps(latest_gps_packet.__dict__)
            tracking_payload = latest_tracking_results.to_json() 
            
            payload = {
                'session_id': SCRIPT_SESSION_ID, 
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}"
            }
            
            response = requests.post(SERVER_URL_FULL_LOG, data=payload, timeout=1.0)

        except requests.exceptions.Timeout:
            pass 
        except requests.exceptions.RequestException as e:
            print(f"[Log Thread] 送信エラー: {e}")
        except Exception:
            pass
            
    print("[Log Thread] 終了します。")

# --- 3. イベント送信・保存スレッド ---
def submit_event_thread(frame, event_summary, gps_packet, current_fps):
    global SCRIPT_SESSION_ID, UPLOAD_IMAGE_WIDTH, LOCAL_LOG_DIR, LOCAL_LOG_FILE
    
    try:
        timestamp = datetime.datetime.now().isoformat()
        safe_timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'
        # GPSパケットがあれば速度を取得 (なければ0.0)
        spd = getattr(gps_packet, 'speed', 0.0)
        
        # ==========================================
        # ★ 1. ローカルへの保存処理 (高画質 & CSV)
        # ==========================================
        
        # 画像保存
        local_img_filename = f"detect_{safe_timestamp}.jpg"
        local_img_path = os.path.join(LOCAL_LOG_DIR, local_img_filename)
        cv2.imwrite(local_img_path, frame)
        print(f"[Event] ローカル保存完了: {local_img_path}")

        # CSVに追記 (速度列も追加しておくと便利なので追加します)
        with csv_lock:
            csv_path = os.path.join(LOCAL_LOG_DIR, LOCAL_LOG_FILE)
            file_exists = os.path.isfile(csv_path)
            
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['timestamp', 'latitude', 'longitude', 'speed_ms', 'image_filename', 'yolo_result', 'session_id', 'fps'])
                writer.writerow([timestamp, lat, lon, f"{spd:.2f}", local_img_filename, event_summary, SCRIPT_SESSION_ID, f"{current_fps:.2f}"])

        # ==========================================
        # ★ 2. サーバへの送信処理 (リサイズ & POST)
        # ==========================================
        
        event_data = {
            'session_id': SCRIPT_SESSION_ID,
            'timestamp': timestamp,
            'latitude': lat,
            'longitude': lon,
            'yolo_result': event_summary,
            'fps': f"{current_fps:.2f}"
            # upload.phpは現在speedを受け取らない仕様ですが、将来的に受け取る場合はここに 'speed': spd を追加
        }

        # 画像のリサイズ
        h, w = frame.shape[:2]
        if w > UPLOAD_IMAGE_WIDTH:
            scale = UPLOAD_IMAGE_WIDTH / w
            new_h = int(h * scale)
            upload_frame = cv2.resize(frame, (UPLOAD_IMAGE_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        else:
            upload_frame = frame

        is_success, buffer = cv2.imencode(".jpg", upload_frame)
        if not is_success:
            return

        image_bytes = io.BytesIO(buffer)
        event_files = {
            'detection_image': ('detection.jpg', image_bytes, 'image/jpeg')
        }

        print(f"[Event] サーバ送信開始... ({event_summary})")
        response = requests.post(SERVER_URL_EVENT, data=event_data, files=event_files, timeout=10.0)
        print(f"[Event] 送信完了 Status: {response.status_code}")

    except Exception as e:
        print(f"[Event] エラー発生: {e}")

# --- 4. 逆走イベントハンドラ ---
def handle_wrong_way_event(frame, event_summary, gps_packet, current_fps):
    print(f"--- 逆走イベント検出！ {event_summary} ---")
    event_thread = threading.Thread(
        target=submit_event_thread, 
        args=(frame.copy(), event_summary, gps_packet, current_fps), 
        daemon=True
    )
    event_thread.start()

# --- 5. カメラ読み込みスレッド ---
def camera_thread_worker(device_id, width, height, fps):
    global latest_frame, frame_lock, stop_thread_flag
    print("[Camera Thread] 開始")
    
    cap = cv2.VideoCapture(device_id) 
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    if not cap.isOpened():
        print("[Camera Thread] エラー: カメラオープン失敗")
        stop_thread_flag = True 
        return

    while not stop_thread_flag:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01) 
            continue
        with frame_lock:
            latest_frame = frame
            
    cap.release() 
    print("[Camera Thread] 終了")


# --- 6. 動画保存 ＋ 描画ワーカースレッド ---
def video_writer_thread_worker(in_queue, session_id, fps, width, height):
    global display_queue, HEADLESS
    print("[Video Thread] 開始")
    
    try:
        if not os.path.exists(VIDEO_SAVE_DIRECTORY):
            os.makedirs(VIDEO_SAVE_DIRECTORY)
    except OSError:
        return

    output_filename = os.path.join(VIDEO_SAVE_DIRECTORY, f"detection_output_{session_id}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
    
    try:
        while True:
            item = in_queue.get()
            if item is None: break 
            frame, results_list, current_fps = item
            
            # 描画処理
            annotated_frame = results_list[0].plot()
            cv2.putText(annotated_frame, f"FPS: {current_fps:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            video_writer.write(annotated_frame)
            
            if not HEADLESS:
                try: display_queue.get_nowait() 
                except queue.Empty: pass 
                try: display_queue.put_nowait(annotated_frame)
                except queue.Full: pass

    except Exception as e:
        print(f"[Video Thread] Error: {e}")
    finally:
        video_writer.release()
    print("[Video Thread] 終了")


# --- 7. メイン処理 ---
def main():
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps, latest_frame, frame_lock, SCRIPT_SESSION_ID, video_queue, display_queue
    
    if not os.path.exists(LOCAL_LOG_DIR):
        os.makedirs(LOCAL_LOG_DIR)
        print(f"[Main] ローカルログ保存用ディレクトリ: {LOCAL_LOG_DIR}")

    gps_thread = threading.Thread(target=gps_thread_worker, daemon=True)
    gps_thread.start()
    
    log_thread = threading.Thread(target=full_log_thread_worker, daemon=True)
    log_thread.start()
    
    print("[Main] モデルロード中...")
    try:
        model = YOLO(MODEL_PATH, task='detect')
    except Exception as e:
        print(f"[Main] モデルロード失敗: {e}")
        stop_thread_flag = True
        return

    cam_thread = threading.Thread(
        target=camera_thread_worker, 
        args=(0, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS), 
        daemon=True
    )
    cam_thread.start()
    
    video_thread = None
    print("[Main] カメラ待機中...")
    first_frame = None
    w, h = 0, 0
    while not stop_thread_flag:
        with frame_lock:
            if latest_frame is not None:
                first_frame = latest_frame.copy()
                h, w, _ = first_frame.shape
                break
        time.sleep(0.01)

    if first_frame is None:
        stop_thread_flag = True
    
    if not stop_thread_flag:
        video_thread = threading.Thread(
            target=video_writer_thread_worker,
            args=(video_queue, SCRIPT_SESSION_ID, CAMERA_FPS, w, h),
            daemon=True
        )
        video_thread.start()
    
    print(f"[Main] 推論ループ開始 (HEADLESS: {HEADLESS})")
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    prev_time = time.time()
    fps_avg = 0.0
    
    try:
        while not stop_thread_flag:
            with frame_lock:
                if latest_frame is None:
                    time.sleep(0.01)
                    continue
                frame = latest_frame.copy()
            
            results_list = model.track(
                frame, 
                persist=True, 
                verbose=False, 
                imgsz=IMGSZ, 
                half=True, 
                tracker=TRACKER_CONFIG
            )
            results = results_list[0] 
            
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
            latest_fps = fps_avg
            
            latest_tracking_results = results 
            video_queue.put((frame, results_list, fps_avg))

            if results.boxes.id is not None:
                for box in results.boxes:
                    if int(box.cls) == APPROACHING_CLASS_ID:
                        track_id = int(box.id)
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Approaching ID:{track_id} Conf:{box.conf.item():.2f}"
                            if latest_gps_packet:
                                handle_wrong_way_event(frame, summary, latest_gps_packet, fps_avg)
                            else:
                                print("[Event] GPS未測位のためスキップ")
            
            if not HEADLESS:
                display_frame = None
                try: display_frame = display_queue.get_nowait()
                except queue.Empty: pass
                
                if display_frame is not None:
                    cv2.imshow('YOLOv8 Tracker', display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
    except KeyboardInterrupt:
        print("\n[Main] 停止シグナル")
    finally:
        stop_thread_flag = True
        if 'gps_thread' in locals() and gps_thread.is_alive(): gps_thread.join(1.0)
        if 'log_thread' in locals() and log_thread.is_alive(): log_thread.join(1.0)
        if 'cam_thread' in locals() and cam_thread.is_alive(): cam_thread.join(1.0)
        if 'video_thread' in locals() and video_thread.is_alive():
            video_queue.put(None)
            video_thread.join(5.0) 
        
        cv2.destroyAllWindows()
        print("[Main] 終了")

if __name__ == "__main__":
    main()
