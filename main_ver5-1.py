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
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"

# ★★★ 変更点 1: v4l2-ctl に基づく解像度 (640x480@30fps) ★★★
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30 
CAMERA_DEVICE_ID = 0 # /dev/video0
# ★★★

FULL_LOG_INTERVAL_SEC = 1.0

# ★★★ 変更点 2: 動画保存を True に戻す ★★★
SAVE_VIDEO = True 
VIDEO_OUTPUT_DIR = "./" 
VIDEO_SAVE_FPS = 16.0 # YOLOの実行速度に合わせる

# 高速化オプション
HEADLESS = False 
IMGSZ = 640 
# ---

# --- グローバル変数 ---
latest_gps_packet = None
latest_tracking_results = None
stop_thread_flag = False
latest_fps = 0.0
latest_frame = None
frame_lock = threading.Lock()

latest_annotated_frame = None
annotated_frame_lock = threading.Lock()
# ---

# --- 1. GPSスレッド ---
def gps_thread_worker():
    global latest_gps_packet, stop_thread_flag
    print("[GPS Thread] gpsd サービスに接続します...", flush=True)
    try:
        connect()
        print("[GPS Thread] 接続成功。データ受信待機中...", flush=True)
        while not stop_thread_flag:
            packet = get_current()
            if packet.mode >= 2:
                latest_gps_packet = packet
            time.sleep(0.1)
    except Exception as e:
        print(f"[GPS Thread] エラー: {e}", flush=True)
    print("[GPS Thread] 終了します。", flush=True)

# --- 2. フルログ送信スレッド ---
def full_log_thread_worker(session_id):
    global latest_gps_packet, latest_tracking_results, latest_fps, stop_thread_flag
    print("[Log Thread] フルログ送信スレッドを開始します。", flush=True)
    
    while not stop_thread_flag:
        try:
            time.sleep(FULL_LOG_INTERVAL_SEC)
            
            if latest_gps_packet is None or latest_tracking_results is None:
                continue
            
            master_timestamp = datetime.datetime.now().isoformat()
            gnss_payload = json.dumps(latest_gps_packet.__dict__)
            
            tracking_payload = "[]"
            if latest_tracking_results is not None and len(latest_tracking_results) > 0:
                 tracking_payload = latest_tracking_results[0].to_json()
            
            payload = {
                'session_id': session_id,
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}"
            }
            
            print("\n[Log Thread] --- Sending Full Log Data (To Server & Terminal) ---", flush=True)
            print(f"Session ID: {session_id}", flush=True)
            print(f"Timestamp: {master_timestamp}", flush=True)
            print(f"FPS: {latest_fps:.2f}", flush=True)
            print(f"GNSS Data: {gnss_payload}", flush=True)
            print(f"Tracking Data: {tracking_payload}", flush=True)
            print("----------------------------------------------------------", flush=True)
            
            response = requests.post(SERVER_URL_FULL_LOG, data=payload, timeout=1.0)

        except requests.exceptions.Timeout:
            print("[Log Thread] フルログ送信がタイムアウトしました。", flush=True)
        except requests.exceptions.RequestException as e:
            print(f"[Log Thread] フルログ送信エラー: {e}", flush=True)
        except Exception as e:
            print(f"[Log Thread] ログスレッドで予期せぬエラー: {e}", flush=True)
            
    print("[Log Thread] 終了します。", flush=True)


# --- 3. イベント送信スレッド ---
def submit_event_thread(frame, event_summary, gps_packet, current_fps):
    try:
        print(f"[Event Thread] 送信処理を開始... (概要: {event_summary})", flush=True)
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
            print("[Event Thread] 画像のエンコードに失敗しました。", flush=True)
            return

        image_bytes = io.BytesIO(buffer)
        event_files = {
            'detection_image': ('detection.jpg', image_bytes, 'image/jpeg')
        }

        print("[Event Thread] --- Sending Event Data (To Server & Terminal) ---", flush=True)
        print(json.dumps(event_data, indent=2), flush=True)
        print(f"[Event Thread] Image Size (bytes): {image_bytes.getbuffer().nbytes}", flush=True)
        print("-----------------------------------------------------", flush=True)
        
        response = requests.post(SERVER_URL_EVENT, data=event_data, files=event_files, timeout=5.0)
        
        try:
            print(f"[Event Thread] 送信完了: {response.json()}", flush=True)
        except json.JSONDecodeError:
            print(f"[Event Thread] 送信成功。ただしサーバー応答がJSONではありません (PHPエラーの可能性あり):", flush=True)
            print(f"Response Status: {response.status_code}", flush=True)
            print(f"Response Text: {response.text}", flush=True)
            
        print(f"[Event Thread] 処理終了 ------------------------", flush=True)

    except requests.exceptions.RequestException as e:
        print(f"[Event Thread] 逆走イベントの送信に失敗: {e}", flush=True)
    except Exception as e:
        print(f"[Event Thread] イベント処理中に予期せぬエラー: {e}", flush=True)

def handle_wrong_way_event(frame, event_summary, gps_packet, current_fps):
    print(f"--- 逆走イベント検出！ 概要: {event_summary} ---", flush=True)
    print(f"[Event] 送信スレッドをバックグラウンドで開始します...", flush=True)
    
    event_thread = threading.Thread(
        target=submit_event_thread, 
        args=(frame.copy(), event_summary, gps_packet, current_fps), 
        daemon=True
    )
    event_thread.start()


# --- 4. カメラ読み込みスレッド --- (シンプル版)
def camera_thread_worker(cap_object):
    global latest_frame, frame_lock, stop_thread_flag
    print(f"[Camera Thread] フレーム読み込みループを開始します。", flush=True)

    while not stop_thread_flag:
        ret, frame = cap_object.read() # フレームを読み込むだけ
        if not ret:
            print("[Camera Thread] フレームの取得に失敗しました。", flush=True)
            time.sleep(0.01) 
            continue
        
        with frame_lock:
            latest_frame = frame
            
    print("[Camera Thread] フレーム読み込みループを終了します。", flush=True)


# --- 5. 動画書き込みスレッド ---
def video_writer_thread_worker(video_out, save_fps):
    global stop_thread_flag, latest_annotated_frame, annotated_frame_lock
    print(f"[Writer Thread] 動画書き込みスレッドを開始します (FPS: {save_fps})", flush=True)
    frame_duration = 1.0 / save_fps
    frame_to_write = None
    frame_count = 0
    while not stop_thread_flag:
        loop_start_time = time.time()
        with annotated_frame_lock:
            if latest_annotated_frame is not None:
                if latest_annotated_frame.dtype == np.uint8:
                    frame_to_write = latest_annotated_frame.copy()
                else:
                    print(f"[Writer Thread] エラー: フレームの型が uint8 ではありません (型: {latest_annotated_frame.dtype})", flush=True)
                    frame_to_write = None
        if frame_to_write is not None:
            try:
                video_out.write(frame_to_write)
                frame_count += 1
            except Exception as e:
                print(f"[Writer Thread] video_out.write() で致命的エラーが発生: {e}", flush=True)
                break
        else:
            if stop_thread_flag:
                break
            time.sleep(frame_duration) 
        elapsed = time.time() - loop_start_time
        sleep_time = frame_duration - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
    print(f"[Writer Thread] 書き込みループを終了します。合計 {frame_count} フレームを書き込みました。", flush=True)


# --- 6. メイン処理 --- (★★★ 構造を大幅に変更 ★★★)
def main():
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps, latest_frame, frame_lock
    global latest_annotated_frame, annotated_frame_lock 
    
    session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    video_out = None
    writer_thread = None
    is_save_video_enabled = SAVE_VIDEO 
    
    # ★★★ 変更点 3: GStreamerを使わない、シンプルなカメラ初期化 ★★★
    print(f"[Main] カメラを初期化します (cv2.VideoCapture({CAMERA_DEVICE_ID}))...", flush=True)
    cap = cv2.VideoCapture(CAMERA_DEVICE_ID) 
    
    if not cap.isOpened():
        print("[Main] 致命的エラー: シンプルな cv2.VideoCapture でカメラを開けませんでした。", flush=True)
        print("[Main] 他のプロセスがカメラを使用しているか、カメラが接続されていません。", flush=True)
        return # プログラムを終了
    
    # 解像度とFPSを設定
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    print(f"[Main] カメラの初期化に成功しました。({CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_FPS}fps を要求)", flush=True)
    # ★★★

    if is_save_video_enabled:
        video_filename = f"{VIDEO_OUTPUT_DIR}output_{session_id}.avi"
        # GStreamer (xvidenc / avimux) パイプライン
        gst_pipeline = (
            f"appsrc ! "
            f"video/x-raw,format=BGR,width={CAMERA_WIDTH},height={CAMERA_HEIGHT},framerate={int(VIDEO_SAVE_FPS)}/1 ! "
            f"videoconvert ! " 
            f"xvidenc ! " 
            f"avimux ! "  
            f"filesink location={video_filename} "
        )
        print(f"[Main] GStreamer VideoWriter を初期化します (ソフトウェアエンコード: xvidenc)", flush=True)
        print(f"[Main] Pipeline: {gst_pipeline}", flush=True)
        
        video_out = cv2.VideoWriter(
            gst_pipeline, 
            cv2.CAP_GSTREAMER, 
            0, 
            float(VIDEO_SAVE_FPS), 
            (CAMERA_WIDTH, CAMERA_HEIGHT)
        )
        
        if not video_out.isOpened():
            print("[Main] エラー: GStreamer VideoWriter (xvidenc / avimux) を初期化できませんでした。", flush=True)
            print("[Main] 動画保存を無効にして続行します。", flush=True)
            is_save_video_enabled = False # 失敗したら動画保存だけ無効化
        else:
            print("[Main] GStreamer VideoWriter (xvidenc) の初期化に成功しました。", flush=True)
            writer_thread = threading.Thread(
                target=video_writer_thread_worker,
                args=(video_out, VIDEO_SAVE_FPS), 
                daemon=True
            )

    # --- スレッドの準備 ---
    gps_thread = threading.Thread(target=gps_thread_worker, daemon=True)
    log_thread = threading.Thread(target=full_log_thread_worker, args=(session_id,), daemon=True)
    
    # 初期化済みの 'cap' オブジェクトをスレッドに渡す
    cam_thread = threading.Thread(
        target=camera_thread_worker, 
        args=(cap,), # cap_object を渡す
        daemon=True
    )
    
    print("[Main] YOLOモデルをロード中...", flush=True)
    try:
        model = YOLO(MODEL_PATH, task='detect')
        print("[Main] モデルのロード成功。", flush=True)
    except Exception as e:
        print(f"[Main] モデルのロードに失敗: {e}", flush=True)
        stop_thread_flag = True
        if video_out is not None:
            video_out.release()
        cap.release()
        return
    
    # --- スレッドの開始 ---
    gps_thread.start()
    log_thread.start()
    cam_thread.start() 
    if writer_thread: 
        writer_thread.start() 
    
    print(f"[Main] 推論ループを開始します (IMGSZ: {IMGSZ}, HEADLESS: {HEADLESS})", flush=True)
    print(f"[Main] ログセッションID: {session_id}", flush=True) 
    print("'q'キーで終了...", flush=True)
    
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    prev_time = time.time()
    fps_avg = 0.0
    
    try:
        while True:
            if stop_thread_flag:
                print("[Main] 停止フラグを検出。ループを終了します。", flush=True)
                break
                
            with frame_lock:
                if latest_frame is None:
                    print("[Main] カメラの最初のフレームを待機中...", flush=True)
                    time.sleep(0.1) 
                    continue
                frame = latest_frame.copy() 
            
            results = model.track(frame, persist=True, verbose=False, imgsz=IMGSZ)
            
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
            latest_fps = fps_avg
            
            latest_tracking_results = results
            
            annotated_frame = results[0].plot()
            annotated_frame_uint8 = annotated_frame.astype(np.uint8)
            
            cv2.putText(annotated_frame_uint8, f"FPS: {fps_avg:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if is_save_video_enabled: 
                with annotated_frame_lock:
                    latest_annotated_frame = annotated_frame_uint8
            
            if results[0].boxes.id is not None:
                for box in results[0].boxes:
                    if int(box.cls) == APPROACHING_CLASS_ID:
                        track_id = int(box.id)
                        
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Approaching detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                            
                            if latest_gps_packet:
                                handle_wrong_way_event(frame, summary, latest_gps_packet, fps_avg)
                            else:
                                print("[Event] GPS Fixがまだないため、イベント送信をスキップします。", flush=True)
            
            if not HEADLESS:
                cv2.imshow('YOLOv8 Tracker', annotated_frame_uint8)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
    except KeyboardInterrupt:
        print("\n[Main] 終了シグナル (Ctrl+C) を受信しました。", flush=True)
    finally:
        print("[Main] クリーンアップ処理を開始します。", flush=True)
        stop_thread_flag = True
        
        if 'gps_thread' in locals() and gps_thread.is_alive():
            gps_thread.join(timeout=1.0)
        if 'log_thread' in locals() and log_thread.is_alive():
            log_thread.join(timeout=2.0)
        if 'cam_thread' in locals() and cam_thread.is_alive():
            cam_thread.join(timeout=1.0)
        if 'writer_thread' in locals() and writer_thread is not None and writer_thread.is_alive():
             print("[Main] 動画書き込みスレッドの終了を待機中...", flush=True)
             writer_thread.join(timeout=3.0) 
             print("[Main] 動画書き込みスレッドが終了しました。", flush=True)
            
        if video_out is not None:
            print("[Main] GStreamer VideoWriter を解放します。", flush=True)
            video_out.release()
            print("[Main] GStreamer VideoWriter を解放しました。", flush=True)

        # メインスレッドで cap を解放
        if 'cap' in locals() and cap.isOpened():
            print("[Main] カメラを解放します。", flush=True)
            cap.release()
            print("[Main] カメラを解放しました。", flush=True)

        cv2.destroyAllWindows()
        print("[Main] 終了しました。", flush=True)

if __name__ == "__main__":
    main()
