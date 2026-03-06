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
import queue # ★ 1. スレッドセーフなキューをインポート

# --- ユーザー設定 ---
MODEL_PATH = 'best.engine'
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0
VIDEO_SAVE_DIRECTORY = "videos" 

# 高速化オプション
HEADLESS = False 
IMGSZ = 640 
TRACKER_CONFIG = 'bytetrack.yaml' # ★ 追記: 高速なトラッカーを指定
# ---

# --- グローバル変数 ---
latest_gps_packet = None
latest_tracking_results = None
stop_thread_flag = False
latest_fps = 0.0
latest_frame = None
frame_lock = threading.Lock()
SCRIPT_SESSION_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
print(f"[Global] Script Session ID: {SCRIPT_SESSION_ID}")

# ★ 2. キューの定義
video_queue = queue.Queue() # 動画保存スレッド用 (推論結果)
display_queue = queue.Queue(maxsize=1) # ★ 追記: 表示スレッド用 (描画済みフレーム)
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
    global latest_gps_packet, latest_tracking_results, latest_fps, stop_thread_flag, SCRIPT_SESSION_ID
    print("[Log Thread] フルログ送信スレッドを開始します。")
    
    while not stop_thread_flag:
        try:
            time.sleep(FULL_LOG_INTERVAL_SEC)
            
            if latest_gps_packet is None or latest_tracking_results is None:
                continue
            
            master_timestamp = datetime.datetime.now().isoformat()
            gnss_payload = json.dumps(latest_gps_packet.__dict__)
            # ★ 注意: latest_tracking_resultsは[0]を使わない
            tracking_payload = latest_tracking_results.to_json() 
            
            payload = {
                'session_id': SCRIPT_SESSION_ID, 
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}"
            }
            
            print(f"\n[Log Thread] Sending Full Log Data (Session: {SCRIPT_SESSION_ID}, FPS: {latest_fps:.2f})")
            
            try:
                print_payload = payload.copy()
                if print_payload.get('gnss_data'):
                    try: print_payload['gnss_data'] = json.loads(print_payload['gnss_data'])
                    except json.JSONDecodeError: pass 
                if print_payload.get('tracking_data'):
                    try: print_payload['tracking_data'] = json.loads(print_payload['tracking_data'])
                    except json.JSONDecodeError: pass 
                print("--- [Log Thread] Full Log Payload (Sending) ---")
                print(json.dumps(print_payload, indent=2, ensure_ascii=False)) 
                print("-------------------------------------------------")
            except Exception as e:
                print(f"[Log Thread] ペイロードの表示処理中にエラー: {e}")

            response = requests.post(SERVER_URL_FULL_LOG, data=payload, timeout=1.0)

        except requests.exceptions.Timeout:
            print("[Log Thread] フルログ送信がタイムアウトしました。")
        except requests.exceptions.RequestException as e:
            print(f"[Log Thread] フルログ送信エラー: {e}")
        except Exception as e:
            print(f"[Log Thread] ログスレッドで予期せぬエラー: {e}")
            
    print("[Log Thread] 終了します。")

# --- 3. イベント送信スレッド --- (変更なし)
def submit_event_thread(frame, event_summary, gps_packet, current_fps):
    global SCRIPT_SESSION_ID
    try:
        print(f"[Event Thread] 送信処理を開始... (概要: {event_summary})")
        timestamp = datetime.datetime.now().isoformat()
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'

        event_data = {
            'session_id': SCRIPT_SESSION_ID,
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
        
        response = requests.post(SERVER_URL_EVENT, data=event_data, files=event_files, timeout=5.0)
        
        print(f"[Event Thread] 送信完了 (Status: {response.status_code})")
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
        stop_thread_flag = True 
        return

    print(f"[Camera Thread] スレッド内でカメラを開きました (要求: {width}x{height}, 実際: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)})")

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


# ★ 6. 動画保存 ＋ 描画ワーカースレッド (★ FPS向上のため修正)
def video_writer_thread_worker(in_queue, session_id, fps, width, height):
    """
    キューから「生のフレーム」と「YOLO結果」を受け取り、
    1. 描画処理 (annotate)
    2. 動画ファイルへの書き込み (write)
    3. 表示キューへの格納 (display)
    を行う専用スレッド。
    """
    global display_queue, HEADLESS
    
    print("[Video Thread] 動画保存/描画スレッドを開始します。")
    
    try:
        if not os.path.exists(VIDEO_SAVE_DIRECTORY):
            os.makedirs(VIDEO_SAVE_DIRECTORY)
            print(f"[Video Thread] 保存先ディレクトリを作成しました: {VIDEO_SAVE_DIRECTORY}")
    except OSError as e:
        print(f"[Video Thread] エラー: 保存先ディレクトリの作成に失敗しました: {e}")
        return

    output_filename = os.path.join(VIDEO_SAVE_DIRECTORY, f"detection_output_{session_id}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print(f"[Video Thread] エラー: 動画保存 (VideoWriter) の初期化に失敗しました。")
        return

    print(f"[Video Thread] 動画保存/描画を初期化 (サイズ: {width}x{height})。出力: {output_filename}")
    
    try:
        while True:
            # キューから (生のフレーム, YOLO結果, FPS) を取得 (ブロッキング)
            item = in_queue.get()
            
            if item is None: # 終了シグナル
                print("[Video Thread] 終了シグナル受信。")
                break 
            
            frame, results, current_fps = item
            
            # --- 1. 描画処理 (メインスレッドから移動) ---
            # results[0] を使う
            annotated_frame = results[0].plot()
            cv2.putText(annotated_frame, f"FPS: {current_fps:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # --- 2. 動画ファイルに書き込む ---
            video_writer.write(annotated_frame)
            
            # --- 3. 表示キューへの格納 ---
            if not HEADLESS:
                try:
                    # 既存のアイテムを捨て、新しいフレームを非同期で入れる
                    display_queue.get_nowait() 
                except queue.Empty:
                    pass # キューが空ならOK
                try:
                    display_queue.put_nowait(annotated_frame)
                except queue.Full:
                    pass # キューが一杯なら(maxsize=1)、次の機会に

    except Exception as e:
        print(f"[Video Thread] 描画/書き込み中に予期せぬエラー: {e}")
    finally:
        video_writer.release()
        print(f"[Video Thread] 動画ファイルを解放しました: {output_filename}")
    print("[Video Thread] 終了します。")


# --- 7. メイン処理 --- (★ FPS向上のため修正)
def main():
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps, latest_frame, frame_lock, SCRIPT_SESSION_ID, video_queue, display_queue
    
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
        args=(0, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS), 
        daemon=True
    )
    cam_thread.start()
    
    # ★ 描画/保存スレッドのオブジェクト
    video_thread = None
    
    # ★ 最初のフレームを待機し、解像度(w, h)を取得
    print("[Main] カメラの最初のフレームを待機中...")
    first_frame = None
    w, h = 0, 0
    while not stop_thread_flag:
        with frame_lock:
            if latest_frame is not None:
                first_frame = latest_frame.copy()
                h, w, _ = first_frame.shape
                break
        time.sleep(0.01) # CPUを占有しないよう少し待つ

    if first_frame is None:
        print("[Main] タイムアウトまたは停止シグナル。終了します。")
        stop_thread_flag = True # 他のスレッドも止める
        # (スレッドのjoin処理はfinallyで行う)
    
    if not stop_thread_flag:
        # ★ 描画/保存スレッドを、取得した解像度で開始
        print(f"[Main] 最初のフレームを取得。解像度: {w}x{h} で描画スレッドを開始します。")
        video_thread = threading.Thread(
            target=video_writer_thread_worker,
            args=(video_queue, SCRIPT_SESSION_ID, CAMERA_FPS, w, h),
            daemon=True
        )
        video_thread.start()
    
    print(f"[Main] 推論ループを開始します (IMGSZ: {IMGSZ}, HEADLESS: {HEADLESS})")
    print("'q'キーで終了...")
    
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    prev_time = time.time()
    fps_avg = 0.0
    
    try:
        while not stop_thread_flag: # stop_thread_flagをメインの条件にする
            
            with frame_lock:
                if latest_frame is None:
                    # (通常ここには来ないが、念のため)
                    print("[Main] フレームがありません。待機中...")
                    time.sleep(0.01)
                    continue
                frame = latest_frame.copy()
            
            # --- ここからメインの推論処理 ---
            
            # ★ 描画処理(plot)をなくし、推論パラメータを追加
            results_list = model.track(
                frame, 
                persist=True, 
                verbose=False, 
                imgsz=IMGSZ, 
                half=True, # ★ FP16推論
                tracker=TRACKER_CONFIG # ★ 高速トラッカー
            )
            
            # results_list はリストなので、最初の要素[0]を取得
            results = results_list[0] 
            
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
            latest_fps = fps_avg
            
            # ★ グローバル変数には results オブジェクト全体を保存
            latest_tracking_results = results 
            
            # ★ 描画処理 (plot, putText) を削除
            
            # ★ 描画/保存スレッドに「生のフレーム」「YOLO結果」「FPS」を渡す
            video_queue.put((frame, results_list, fps_avg))

            # --- イベント検出処理 (変更なし) ---
            if results.boxes.id is not None:
                for box in results.boxes:
                    if int(box.cls) == APPROACHING_CLASS_ID:
                        track_id = int(box.id)
                        
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Approaching detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                            
                            # ★ イベント送信には「生のフレーム」を渡す (変更なし)
                            if latest_gps_packet:
                                handle_wrong_way_event(frame, summary, latest_gps_packet, fps_avg)
                            else:
                                print("[Event] GPS Fixがまだないため、イベント送信をスキップします。")
            
            # ★ 表示処理 (HEADLESS=False の場合)
            if not HEADLESS:
                display_frame = None
                try:
                    # 描画スレッドから最新のフレームを非同期で取得
                    display_frame = display_queue.get_nowait()
                except queue.Empty:
                    pass # キューが空なら、前のフレームを表示し続ける
                
                if display_frame is not None:
                    cv2.imshow('YOLOv8 Tracker', display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[Main] 'q'キー入力を検出。")
                    break
            
    except KeyboardInterrupt:
        print("\n[Main] 終了シグナル (Ctrl+C) を受信しました。")
    finally:
        print("[Main] クリーンアップ処理を開始します。")
        stop_thread_flag = True
        
        # 各スレッドの終了を待つ
        if 'gps_thread' in locals() and gps_thread.is_alive():
            gps_thread.join(timeout=1.0)
        if 'log_thread' in locals() and log_thread.is_alive():
            log_thread.join(timeout=2.0)
        if 'cam_thread' in locals() and cam_thread.is_alive():
            cam_thread.join(timeout=1.0)
            
        # ★ 描画/保存スレッドに終了シグナル(None)を送り、終了を待つ
        if 'video_thread' in locals() and video_thread.is_alive():
            print("[Main] 描画/保存スレッドに終了シグナルを送信します...")
            video_queue.put(None) # 終了シグナル
            video_thread.join(timeout=5.0) 
            if video_thread.is_alive():
                print("[Main] 警告: 描画/保存スレッドが時間内に終了しませんでした。")
        
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
