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

# CAMERA_WIDTH = 960
# CAMERA_HEIGHT = 540
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 360

CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0
# ---

# --- グローバル変数 ---
latest_gps_packet = None
latest_tracking_results = None
stop_thread_flag = False
latest_fps = 0.0  # ★★★ FPSをグローバルで共有 ★★★
# ---

# --- 1. GPSスレッド ---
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

# --- 2. フルログ送信スレッド ---
def full_log_thread_worker():
    # ★★★ グローバルFPS変数を読み込み ★★★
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
                'fps': f"{latest_fps:.2f}"  # ★★★ FPSをペイロードに追加 ★★★
            }
            
            print("\n[Log Thread] --- Sending Full Log Data (To Server & Terminal) ---")
            print(f"Timestamp: {master_timestamp}")
            print(f"FPS: {latest_fps:.2f}") # ★★★ ターミナル表示にFPSを追加 ★★★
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

# --- 3. 逆走イベント送信関数 ---
# ★★★ 引数に current_fps を追加 ★★★
def handle_wrong_way_event(frame, event_summary, gps_packet, current_fps):
    print(f"--- 逆走イベント検出！ ---")
    print(f"概要: {event_summary}")
    
    try:
        timestamp = datetime.datetime.now().isoformat()
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'

        event_data = {
            'timestamp': timestamp,
            'latitude': lat,
            'longitude': lon,
            'yolo_result': event_summary,
            'fps': f"{current_fps:.2f}"  # ★★★ FPSをイベントデータに追加 ★★★
        }
        
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            print("[Event] 画像のエンコードに失敗しました。")
            return

        image_bytes = io.BytesIO(buffer)
        event_files = {
            'detection_image': ('detection.jpg', image_bytes, 'image/jpeg')
        }

        print("[Event] --- Sending Event Data (To Server & Terminal) ---")
        print(json.dumps(event_data, indent=2))
        print(f"[Event] Image Size (bytes): {image_bytes.getbuffer().nbytes}")
        print("-----------------------------------------------------")
        
        response = requests.post(SERVER_URL_EVENT, data=event_data, files=event_files, timeout=5.0)
        
        try:
            print(f"[Event] 送信完了: {response.json()}")
        except json.JSONDecodeError:
            print(f"[Event] 送信成功。ただしサーバー応答がJSONではありません (PHPエラーの可能性あり):")
            print(f"Response Status: {response.status_code}")
            print(f"Response Text: {response.text}")
            
        print(f"------------------------")

    except requests.exceptions.RequestException as e:
        print(f"[Event] 逆走イベントの送信に失敗: {e}")
    except Exception as e:
        print(f"[Event] イベント処理中に予期せぬエラー: {e}")


# --- 4. メイン処理 ---
def main():
    # ★★★ グローバルFPS変数を書き込み ★★★
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps
    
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
    print("[Main] 推論ループを開始します ('q'キーで終了)...")
    
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    # ★★★ FPS計算用の変数を初期化 ★★★
    prev_time = time.time()
    fps_avg = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Main] フレームの取得に失敗しました。")
                break

            results = model.track(frame, persist=True, verbose=False)
            
            # ★★★ FPSの計算と更新 ★★★
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9) # ゼロ除算を防止
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1) # 移動平均で安定化
            latest_fps = fps_avg # グローバル変数を更新
            # ★★★ ここまで ★★★
            
            latest_tracking_results = results
            annotated_frame = results[0].plot()
            
            # ★★★ 描画するFPS情報を計算結果から取得 ★★★
            cv2.putText(annotated_frame, f"FPS: {fps_avg:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if results[0].boxes.id is not None:
                for box in results[0].boxes:
                    if int(box.cls) == APPROACHING_CLASS_ID:
                        track_id = int(box.id)
                        
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Approaching detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                            
                            if latest_gps_packet:
                                # ★★★ イベント送信時にFPS(fps_avg)を渡す ★★★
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
        stop_thread_flag = True
        
        if 'gps_thread' in locals() and gps_thread.is_alive():
            gps_thread.join(timeout=1.0)
        if 'log_thread' in locals() and log_thread.is_alive():
            log_thread.join(timeout=2.0)
            
        cap.release()
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
