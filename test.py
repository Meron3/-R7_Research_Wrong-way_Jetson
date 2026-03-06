import cv2
import serial
import time
from datetime import datetime
import requests
from ultralytics import YOLO

# --- 各種設定 ---

# YOLOモデルのパス
MODEL_PATH = 'your_yolo_model.pt'  # 学習済みモデルのパスを指定

# LINE通知用の設定（ユーザー提供コードを流用）
from linebot.v3.messaging import Configuration, ApiClient, MessagingApi, LocationMessage, PushMessageRequest, TextMessage
LINE_CHANNEL_ACCESS_TOKEN = "YOUR_LINE_CHANNEL_ACCESS_TOKEN"
USER_ID = "YOUR_LINE_USER_ID"
config = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
api_client = ApiClient(configuration=config)
messaging_api = MessagingApi(api_client)

# GPSモジュールの設定
SERIAL_PORT = '/dev/ttyACM0'  # GPSモジュールが接続されているポート
BAUD_RATE = 9600

# サーバーの設定
SERVER_URL = 'https://your-sakura-server.com/upload.php' # さくらサーバーに設置したPHPファイルのアドレス

# --- グローバル変数 ---
current_latitude = 0.0
current_longitude = 0.0

# --- 関数定義 ---

def send_line_notification(latitude, longitude):
    """逆走検出をLINEに通知する関数"""
    try:
        title = "⚠️逆走車を検知しました⚠️"
        note = "安全な行動をとってください"
        msg = f"【{title}】\n{note}"
        
        # テキストメッセージを送信
        text_message = TextMessage(text=msg)
        push_message_request_text = PushMessageRequest(to=USER_ID, messages=[text_message])
        messaging_api.push_message(push_message_request_text)

        # 位置情報を送信
        location_message = LocationMessage(
            title=title,
            address=f"検出地点\n緯度:{latitude}, 経度:{longitude}",
            latitude=latitude,
            longitude=longitude
        )
        push_message_request_loc = PushMessageRequest(to=USER_ID, messages=[location_message])
        messaging_api.push_message(push_message_request_loc)
        print("LINE通知を送信しました。")
    except Exception as e:
        print(f"LINE通知の送信に失敗しました: {e}")


def get_gps_data(ser):
    """GPSモジュールから緯度経度を取得する関数"""
    global current_latitude, current_longitude
    while ser.in_waiting > 0:
        line = ser.readline().decode('ascii', errors='replace').strip()
        if line.startswith('$GPRMC'): # GPRMCセンテンスを推奨
            parts = line.split(',')
            # データが有効（'A'）で、必要なフィールドが存在する場合
            if parts[2] == 'A' and len(parts) > 6:
                try:
                    # 緯度を10進数に変換 (例: 3541.1234,N -> 35.68539)
                    lat_val = float(parts[3])
                    lat_deg = int(lat_val / 100)
                    lat_min = lat_val - lat_deg * 100
                    current_latitude = round(lat_deg + lat_min / 60, 6)
                    if parts[4] == 'S':
                        current_latitude = -current_latitude

                    # 経度を10進数に変換 (例: 13945.4321,E -> 139.75720)
                    lon_val = float(parts[5])
                    lon_deg = int(lon_val / 100)
                    lon_min = lon_val - lon_deg * 100
                    current_longitude = round(lon_deg + lon_min / 60, 6)
                    if parts[6] == 'W':
                        current_longitude = -current_longitude
                    
                    # print(f"GPS受信: Lat={current_latitude}, Lon={current_longitude}")
                    return True # 正しく取得できたらTrue
                except ValueError:
                    # print("GPSデータのパースに失敗")
                    return False
    return False

def send_to_server(image, yolo_result):
    """検出結果をサーバーに送信する関数"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 検出結果をテキストに整形
    result_text = ""
    for r in yolo_result:
        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            conf = float(box.conf)
            result_text += f"Class: {cls_name}, Confidence: {conf:.2f}\n"

    # 画像をメモリ上でJPEG形式にエンコード
    _, img_encoded = cv2.imencode('.jpg', image)
    
    # 送信するデータ
    payload = {
        'timestamp': timestamp,
        'latitude': current_latitude,
        'longitude': current_longitude,
        'yolo_result': result_text
    }
    
    # 送信するファイル
    files = {
        'detection_image': ('detection.jpg', img_encoded.tobytes(), 'image/jpeg')
    }

    try:
        response = requests.post(SERVER_URL, data=payload, files=files, timeout=10)
        if response.status_code == 200:
            print("サーバーへのデータ送信に成功しました。")
        else:
            print(f"サーバーへのデータ送信に失敗しました。Status Code: {response.status_code}")
    except Exception as e:
        print(f"サーバーへの送信中にエラーが発生しました: {e}")


# --- メイン処理 ---

if __name__ == "__main__":
    # YOLOモデルのロード
    model = YOLO(MODEL_PATH)
    
    # GPSの初期化
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("GPSモジュールに接続しました。")
    except Exception as e:
        print(f"GPSモジュールに接続できませんでした: {e}")
        ser = None
        
    # カメラの初期化 (0はデフォルトのカメラ)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("カメラを開けませんでした。")
        exit()

    print("逆走車検出システムを開始します。")
    
    last_detection_time = 0
    detection_interval = 10 # 検出後のクールダウンタイム（秒）

    while True:
        # GPSデータを更新
        if ser:
            get_gps_data(ser)
        
        # カメラからフレームを取得
        ret, frame = cap.read()
        if not ret:
            break
            
        # YOLOで推論
        results = model(frame, verbose=False) # verbose=Falseでログ出力を抑制

        detected = False
        # 結果を処理
        for r in results:
            for box in r.boxes:
                # 'approaching' クラス (クラスIDはモデルによる) を検出した場合
                # 例としてクラスID 0 を 'approaching' とします
                if int(box.cls) == 0 and float(box.conf) > 0.6: # 信頼度60%以上
                    detected = True
                    # バウンディングボックスを描画
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = f"{model.names[int(box.cls)]} {box.conf[0]:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        
        # 画面に表示
        cv2.imshow('Wrong-way Vehicle Detection', frame)
        
        # 逆走車を検出し、前回の検出から一定時間経過している場合
        if detected and (time.time() - last_detection_time > detection_interval):
            print("逆走車を検出しました！")
            last_detection_time = time.time()
            
            # LINE通知
            send_line_notification(current_latitude, current_longitude)
            
            # サーバーにデータ送信
            send_to_server(frame, results)

        # 'q'キーで終了
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # リソースを解放
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
