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
# import uuid # UUIDは使わないので削除 (またはコメントアウト)

# --- ユーザー設定 ---
MODEL_PATH = 'best.engine'
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0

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
# ★ セッションIDをUUIDから日時文字列に変更
SCRIPT_SESSION_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
print(f"[Global] Script Session ID: {SCRIPT_SESSION_ID}")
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

# --- 2. フルログ送信スレッド --- (セッションID対応)
def full_log_thread_worker():
    global latest_gps_packet, latest_tracking_results, latest_fps, stop_thread_flag, SCRIPT_SESSION_ID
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
                'session_id': SCRIPT_SESSION_ID, # ★ セッションIDを追加
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}"
            }
            
            print(f"\n[Log Thread] Sending Full Log Data (Session: {SCRIPT_SESSION_ID})")
            # print(f"Timestamp: {master_timestamp}") # ログが多すぎる場合はコメントアウト
            # print(f"FPS: {latest_fps:.2f}")
            # print(f"GNSS Data: {gnss_payload}")
            # print(f"Tracking Data: {tracking_payload}")
            # print("----------------------------------------------------------")
            
            response = requests.post(SERVER_URL_FULL_LOG, data=payload, timeout=1.0)

        except requests.exceptions.Timeout:
            print("[Log Thread] フルログ送信がタイムアウトしました。")
        except requests.exceptions.RequestException as e:
            print(f"[Log Thread] フルログ送信エラー: {e}")
        except Exception as e:
            print(f"[Log Thread] ログスレッドで予期せぬエラー: {e}")
            
    print("[Log Thread] 終了します。")


# --- 3. イベント送信スレッド (セッションID対応) ---
def submit_event_thread(frame, event_summary, gps_packet, current_fps):
    global SCRIPT_SESSION_ID
    try:
        print(f"[Event Thread] 送信処理を開始... (概要: {event_summary})")
        timestamp = datetime.datetime.now().isoformat()
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'

        event_data = {
            'session_id': SCRIPT_SESSION_ID, # ★ セッションIDを追加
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

# --- 4. 逆走イベントハンドラ --- (変更なし)
def handle_wrong_way_event(frame, event_summary, gps_packet, current_fps):
    print(f"--- 逆走イベント検出！ 概要: {event_summary} ---")
    print(f"[Event] 送信スレッドをバックグラウンドで開始します...")
    
    event_thread = threading.Thread(
        target=submit_event_thread, 
        args=(frame.copy(), event_summary, gps_packet, current_fps), 
        daemon=True
    )
    event_thread.start()


# --- 5. カメラ読み込みスレッド --- (変更なし)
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
        stop_thread_flag = True # メインスレッドに終了を促す
        return

    print(f"[Camera Thread] スレッド内でカメラを開きました (要求: {width}x{height}, 実際: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)})")

    while not stop_thread_flag:
        ret, frame = cap.read()
        if not ret:
            print("[Camera Thread] フレームの取得に失敗しました。")
            time.sleep(0.01) # 少し待つ
            continue
        
        # 取得したフレームをグローバル変数に書き込む
        with frame_lock:
            latest_frame = frame
            
    cap.release() # スレッド終了時にカメラを解放
    print("[Camera Thread] カメラをリリースして終了します。")


# --- 6. メイン処理 --- (★ 動画保存の不具合修正)
def main():
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps, latest_frame, frame_lock, SCRIPT_SESSION_ID
    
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

    print("[Main] カメラキャプチャスレッドを開始します...")
    cam_thread = threading.Thread(
        target=camera_thread_worker, 
        args=(0, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS), # capオブジェクトの代わりに設定値を渡す
        daemon=True
    )
    cam_thread.start()
    
    # ★ VideoWriter をここでは None で初期化 (サイズ決定前)
    video_writer = None
    output_filename = "" # ファイル名も後で設定
    
    print(f"[Main] 推論ループを開始します (IMGSZ: {IMGSZ}, HEADLESS: {HEADLESS})")
    print("'q'キーで終了...")
    
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    prev_time = time.time()
    fps_avg = 0.0
    
    try:
        while True:
            # stop_thread_flagがTrueになったら（カメラエラー等）ループを抜ける
            if stop_thread_flag:
                print("[Main] 停止フラグを検出。ループを終了します。")
                break
                
            with frame_lock:
                if latest_frame is None:
                    print("[Main] カメラの最初のフレームを待機中...")
                    time.sleep(0.1) # 0.1秒待つ
                    continue
                frame = latest_frame.copy()
            
            # --- ここからメインの推論処理 ---
            
            results = model.track(frame, persist=True, verbose=False, imgsz=IMGSZ)
            
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
            latest_fps = fps_avg
            
            latest_tracking_results = results
            
            # アノテーション済みフレームを作成 (動画保存のためHEADLESSでも実行)
            annotated_frame = results[0].plot()
            cv2.putText(annotated_frame, f"FPS: {fps_avg:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # ★ 最初のフレームの「実際のサイズ」で VideoWriter を初期化
            if video_writer is None:
                # annotated_frame の実際の 高(h), 幅(w) を取得
                h, w, _ = annotated_frame.shape
                
                # ★ 動画ファイル名に SCRIPT_SESSION_ID (日時) を使用
                output_filename = f"detection_output_{SCRIPT_SESSION_ID}.mp4" 
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(output_filename, fourcc, CAMERA_FPS, (w, h))
                
                if video_writer.isOpened():
                    print(f"[Main] 動画保存を初期化しました (実際のサイズ: {w}x{h})。出力ファイル: {output_filename}")
                else:
                    print(f"[Main] エラー: 動画保存 (VideoWriter) の初期化に失敗しました。")
                    video_writer = None # 念のためNoneに戻す

            # ★ VideoWriter が正常に初期化されていればフレームを書き込む
            if video_writer:
                video_writer.write(annotated_frame)

            if results[0].boxes.id is not None:
                for box in results[0].boxes:
                    if int(box.cls) == APPROACHING_CLASS_ID:
                        track_id = int(box.id)
                        
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Approaching detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                            
                            # 注意: イベント送信にはアノテーション前の 'frame' を渡す
                            if latest_gps_packet:
                                handle_wrong_way_event(frame, summary, latest_gps_packet, fps_avg)
                            else:
                                print("[Event] GPS Fixがまだないため、イベント送信をスキップします。")
            
            if not HEADLESS:
                cv2.imshow('YOLOv8 Tracker', annotated_frame) # 表示はアノテーション済み
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
    except KeyboardInterrupt:
        print("\n[Main] 終了シグナル (Ctrl+C) を受信しました。")
    finally:
        print("[Main] クリーンアップ処理を開始します。")
        stop_thread_flag = True
        
        if 'gps_thread' in locals() and gps_thread.is_alive():
            gps_thread.join(timeout=1.0)
        if 'log_thread' in locals() and log_thread.is_alive():
            log_thread.join(timeout=2.0)
        if 'cam_thread' in locals() and cam_thread.is_alive():
            cam_thread.join(timeout=1.0)
            
        # ★ VideoWriter を解放
        if 'video_writer' in locals() and video_writer:
            video_writer.release()
            print(f"[Main] 動画ファイルを解放しました: {output_filename}")
        
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
