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
import os # ★ 追記
import queue # ★ 1. スレッドセーフなキューをインポート

# --- ユーザー設定 ---
MODEL_PATH = 'best.engine'
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0
VIDEO_SAVE_DIRECTORY = "videos" # ★ 追記: 動画の保存先ディレクトリ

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
SCRIPT_SESSION_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
print(f"[Global] Script Session ID: {SCRIPT_SESSION_ID}")

# ★ 2. 動画保存用のスレッドセーフなキュー
video_queue = queue.Queue()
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

# --- 2. フルログ送信スレッド --- (★ ログ出力 修正)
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
                'session_id': SCRIPT_SESSION_ID, 
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload,
                'fps': f"{latest_fps:.2f}"
            }
            
            # (print文は簡略化)
            print(f"\n[Log Thread] Sending Full Log Data (Session: {SCRIPT_SESSION_ID}, FPS: {latest_fps:.2f})")
            
            # ★ ユーザー要求: 送信するペイロードをターミナルに表示
            try:
                # 表示用にペイロードをディープコピー
                print_payload = payload.copy()
                
                # ネストされたJSON文字列を辞書/リストに戻す (見やすくするため)
                if print_payload.get('gnss_data'):
                    try:
                        print_payload['gnss_data'] = json.loads(print_payload['gnss_data'])
                    except json.JSONDecodeError:
                        pass # デコード失敗時は元の文字列のまま
                
                if print_payload.get('tracking_data'):
                    try:
                        print_payload['tracking_data'] = json.loads(print_payload['tracking_data'])
                    except json.JSONDecodeError:
                         pass # デコード失敗時は元の文字列のまま

                print("--- [Log Thread] Full Log Payload (Sending) ---")
                print(json.dumps(print_payload, indent=2, ensure_ascii=False)) # ensure_ascii=False で日本語対応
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


# ★ 6. (新規) 動画保存ワーカースレッド (★ 保存先ディレクトリ 修正)
def video_writer_thread_worker(queue, session_id, fps, width, height):
    """
    キューからフレームを受け取り、動画ファイルに書き込む専用スレッド
    """
    print("[Video Thread] 動画保存スレッドを開始します。")

    # ★ ユーザー要求: 保存先ディレクトリが存在しない場合は作成
    try:
        if not os.path.exists(VIDEO_SAVE_DIRECTORY):
            os.makedirs(VIDEO_SAVE_DIRECTORY)
            print(f"[Video Thread] 保存先ディレクトリを作成しました: {VIDEO_SAVE_DIRECTORY}")
    except OSError as e:
        print(f"[Video Thread] エラー: 保存先ディレクトリの作成に失敗しました: {e}")
        return # ディレクトリが作れないならスレッド終了

    # ★ ユーザー要求: 保存先パスを os.path.join で結合
    output_filename = os.path.join(VIDEO_SAVE_DIRECTORY, f"detection_output_{session_id}.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print(f"[Video Thread] エラー: 動画保存 (VideoWriter) の初期化に失敗しました。")
        return # スレッド終了

    print(f"[Video Thread] 動画保存を初期化しました (サイズ: {width}x{height})。出力: {output_filename}")
    
    try:
        while True:
            # キューからフレームを取得 (ブロッキング)
            frame = queue.get()
            
            if frame is None: # 終了シグナル
                print("[Video Thread] 終了シグナル受信。")
                break # ループを抜ける
                
            # フレームを動画ファイルに書き込む
            video_writer.write(frame)
            
    except Exception as e:
        print(f"[Video Thread] 書き込み中に予期せぬエラー: {e}")
    finally:
        video_writer.release()
        print(f"[Video Thread] 動画ファイルを解放しました: {output_filename}")
    print("[Video Thread] 終了します。")


# --- 7. メイン処理 --- (★ 動画保存スレッド化対応)
def main():
    global latest_tracking_results, latest_gps_packet, stop_thread_flag, latest_fps, latest_frame, frame_lock, SCRIPT_SESSION_ID, video_queue
    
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
    
    # ★ VideoWriterの代わりに、動画保存スレッドのオブジェクトを管理
    video_thread = None
    
    print(f"[Main] 推論ループを開始します (IMGSZ: {IMGSZ}, HEADLESS: {HEADLESS})")
    print("'q'キーで終了...")
    
    detected_event_ids = set() 
    APPROACHING_CLASS_ID = 0
    
    prev_time = time.time()
    fps_avg = 0.0
    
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
                frame = latest_frame.copy()
            
            # --- ここからメインの推論処理 ---
            
            results = model.track(frame, persist=True, verbose=False, imgsz=IMGSZ)
            
            curr_time = time.time()
            fps_now = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time
            fps_avg = (fps_avg * 0.9) + (fps_now * 0.1)
            latest_fps = fps_avg
            
            latest_tracking_results = results
            
            annotated_frame = results[0].plot()
            cv2.putText(annotated_frame, f"FPS: {fps_avg:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # ★ 最初のフレームで「実際のサイズ」を取得し、動画保存スレッドを開始
            if video_thread is None:
                h, w, _ = annotated_frame.shape
                
                # スレッドを作成し、開始する
                video_thread = threading.Thread(
                    target=video_writer_thread_worker,
                    args=(video_queue, SCRIPT_SESSION_ID, CAMERA_FPS, w, h),
                    daemon=True # メインスレッド終了時に道連れ (ただしjoinで待つ)
                )
                video_thread.start()

            # ★ VideoWriter.write() の代わりにキューにフレームを入れる
            # video_threadが初期化されるまでの間にもしフレームが入っても、
            # キューが保持してくれる (ただし通常はほぼ同時に初期化される)
            video_queue.put(annotated_frame)

            # --- イベント検出処理 (変更なし) ---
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
                                print("[Event] GPS Fixがまだないため、イベント送信をスキップします。")
            
            if not HEADLESS:
                cv2.imshow('YOLOv8 Tracker', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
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
            
        # ★ 動画保存スレッドに終了シグナル(None)を送り、終了を待つ
        if 'video_thread' in locals() and video_thread.is_alive():
            print("[Main] 動画保存スレッドに終了シグナルを送信します...")
            video_queue.put(None) # 終了シグナル
            video_thread.join(timeout=5.0) # 5秒待つ
            if video_thread.is_alive():
                print("[Main] 警告: 動画保存スレッドが時間内に終了しませんでした。")
        
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
