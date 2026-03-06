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
MODEL_PATH = 'best.engine'      # ご自身のモデルパス
# SERVER_URL_EVENT = "http://YOUR_SERVER_IP/upload.php"      # ★既存のイベント用URL
SERVER_URL_EVENT = "https://technofarmer.sakura.ne.jp/experiment_reverse/upload.php"

# SERVER_URL_FULL_LOG = "http://YOUR_SERVER_IP/log_full_data.php" # ★新しいフルログ用URL
SERVER_URL_FULL_LOG = "https://technofarmer.sakura.ne.jp/experiment_reverse/log_full_data.php"

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540
CAMERA_FPS = 30
FULL_LOG_INTERVAL_SEC = 1.0     # フルログをサーバーに送信する間隔 (秒)
# ---

# --- グローバル変数 ---
# スレッド間で最新のデータを共有するための変数
latest_gps_packet = None
latest_tracking_results = None
stop_thread_flag = False

# --- 1. GPSスレッド ---
# gpsdからデータを取得し続けるバックグラウンドスレッド
def gps_thread_worker():
    global latest_gps_packet, stop_thread_flag
    print("[GPS Thread] gpsd サービスに接続します...")
    try:
        connect()
        print("[GPS Thread] 接続成功。データ受信待機中...")
        while not stop_thread_flag:
            packet = get_current()
            if packet.mode >= 2: # 2Dまたは3D Fix
                latest_gps_packet = packet
            time.sleep(0.1) # 10Hzでポーリング
    except Exception as e:
        print(f"[GPS Thread] エラー: {e}")
    print("[GPS Thread] 終了します。")

# --- 2. フルログ送信スレッド ---
# 1秒ごとに最新データをサーバーにPOSTするバックグラウンドスレッド
def full_log_thread_worker():
    global latest_gps_packet, latest_tracking_results, stop_thread_flag
    print("[Log Thread] フルログ送信スレッドを開始します。")
    
    while not stop_thread_flag:
        try:
            # 前回の送信から指定秒数待機
            time.sleep(FULL_LOG_INTERVAL_SEC)
            
            if latest_gps_packet is None or latest_tracking_results is None:
                # print("[Log Thread] GPSまたはYOLOデータがまだありません。スキップします。")
                continue
            
            # Jetson側のタイムスタンプ
            master_timestamp = datetime.datetime.now().isoformat()
            
            # 送信するデータを作成
            gnss_payload = json.dumps(latest_gps_packet.__dict__)
            
            # ★★★ ここを修正しました ★★★
            # (変更前) tracking_payload = latest_tracking_results[0].tojson()
            # (変更後) 'to_json' に修正
            tracking_payload = latest_tracking_results[0].to_json()
            # ★★★ 修正箇所ここまで ★★★
            
            payload = {
                'timestamp': master_timestamp,
                'gnss_data': gnss_payload,
                'tracking_data': tracking_payload
            }
            
            # サーバーにPOST
            # タイムアウトを短く設定し、メインループをブロックしないようにする
            response = requests.post(SERVER_URL_FULL_LOG, data=payload, timeout=1.0)
            # print(f"[Log Thread] フルログ送信: {response.json()}")

        except requests.exceptions.Timeout:
            print("[Log Thread] フルログ送信がタイムアウトしました。")
        except requests.exceptions.RequestException as e:
            print(f"[Log Thread] フルログ送信エラー: {e}")
        except Exception as e:
            print(f"[Log Thread] ログスレッドで予期せぬエラー: {e}")
            
    print("[Log Thread] 終了します。")


# --- 3. 逆走イベント送信関数 ---
# (これはメインスレッドから呼び出される)
def handle_wrong_way_event(frame, event_summary, gps_packet):
    print(f"--- 逆走イベント検出！ ---")
    print(f"概要: {event_summary}")
    
    try:
        # 1. データを準備
        timestamp = datetime.datetime.now().isoformat()
        lat = gps_packet.lat if gps_packet else '0.0'
        lon = gps_packet.lon if gps_packet else '0.0'

        event_data = {
            'timestamp': timestamp,
            'latitude': lat,
            'longitude': lon,
            'yolo_result': event_summary
        }
        
        # 2. 画像をメモリ上でエンコード
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            print("[Event] 画像のエンコードに失敗しました。")
            return

        image_bytes = io.BytesIO(buffer)
        event_files = {
            'detection_image': ('detection.jpg', image_bytes, 'image/jpeg')
        }
        
        # 3. 既存の `upload.php` に送信
        response = requests.post(SERVER_URL_EVENT, data=event_data, files=event_files, timeout=5.0)
        
        # ★★★ ここを修正しました ★★★
        # (変更前) except requests.exceptions.JSONDecodeError:
        # (変更後) except json.JSONDecodeError:
        try:
            # サーバーが期待通りJSONを返した場合
            print(f"[Event] 送信完了: {response.json()}")
        except json.JSONDecodeError:
            # サーバーがJSON以外（PHPエラー文など）を返した場合
            print(f"[Event] 送信成功。ただしサーバー応答がJSONではありません (PHPエラーの可能性あり):")
            print(f"Response Status: {response.status_code}")
            # サーバーが返した生テキストを表示（ここにPHPエラーが出るはず）
            print(f"Response Text: {response.text}")
        # ★★★ 修正箇所ここまで ★★★
            
        print(f"------------------------")

    except requests.exceptions.RequestException as e:
        print(f"[Event] 逆走イベントの送信に失敗: {e}")
    except Exception as e:
        print(f"[Event] イベント処理中に予期せぬエラー: {e}")

# --- 4. メイン処理 ---
def main():
    global latest_tracking_results, latest_gps_packet, stop_thread_flag
    
    # --- スレッドの開始 ---
    gps_thread = threading.Thread(target=gps_thread_worker, daemon=True)
    gps_thread.start()
    
    log_thread = threading.Thread(target=full_log_thread_worker, daemon=True)
    log_thread.start()
    
    # --- モデルのロード ---
    print("[Main] YOLOモデルをロード中...")
    try:
        model = YOLO(MODEL_PATH, task='detect')
        print("[Main] モデルのロード成功。")
    except Exception as e:
        print(f"[Main] モデルのロードに失敗: {e}")
        stop_thread_flag = True
        return

    # --- カメラの初期化 ---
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
    
    # 逆走検出のための追跡ID管理
    detected_event_ids = set() 
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Main] フレームの取得に失敗しました。")
                break

            # --- YOLO追跡の実行 ---
            # `persist=True` は追跡を継続するために重要
            results = model.track(frame, persist=True, verbose=False)
            
            # 最新の推論結果をグローバル変数に保存
            latest_tracking_results = results
            
            # 結果を描画
            annotated_frame = results[0].plot()

            # --- ★ 逆走イベントの検出ロジック (要実装) ---
            # ここは、ご自身の「逆走」の定義に合わせて実装する必要があります
            
            # 例: 'wrong_way' (クラスID 1) が検出されたら
            WRONG_WAY_CLASS_ID = 1 # ★ご自身のクラスIDに合わせてください
            
            if results[0].boxes.id is not None: # 追跡IDが取れているか
                for box in results[0].boxes:
                    if int(box.cls) == WRONG_WAY_CLASS_ID:
                        track_id = int(box.id)
                        
                        # このIDのイベントをまだ送信していなければ、送信する
                        if track_id not in detected_event_ids:
                            detected_event_ids.add(track_id)
                            summary = f"Wrong way detected. ID: {track_id}, Conf: {box.conf.item():.2f}"
                            
                            # イベント送信関数を呼び出す
                            # (送信処理は重い可能性があるので、ここでは呼び出すだけ)
                            # (より高度にするなら、送信も別スレッドにキューイングします)
                            if latest_gps_packet:
                                handle_wrong_way_event(frame, summary, latest_gps_packet)
                            else:
                                print("[Event] GPS Fixがまだないため、イベント送信をスキップします。")
            
            # --- 画面表示 ---
            cv2.imshow('YOLOv8 Tracker', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n[Main] 終了シグナルを受信しました。")
    finally:
        # --- 終了処理 ---
        print("[Main] クリーンアップ処理を開始します。")
        stop_thread_flag = True # すべてのバックグラウンドスレッドに終了を通知
        
        if 'gps_thread' in locals() and gps_thread.is_alive():
            gps_thread.join(timeout=1.0)
        if 'log_thread' in locals() and log_thread.is_alive():
            log_thread.join(timeout=2.0) # ログ送信が完了するのを少し待つ
            
        cap.release()
        cv2.destroyAllWindows()
        print("[Main] 終了しました。")

if __name__ == "__main__":
    main()
