import serial
import time
import sys

# --- 設定 ---
# メインスクリプトと同じポートとボーレートを指定してください
SERIAL_PORT = '/dev/ttyACM0' 
BAUD_RATE = 4800
# ---

# グローバル変数
current_latitude = 0.0
current_longitude = 0.0

def get_gps_data(ser):
    """メインスクリプトからコピーした関数"""
    global current_latitude, current_longitude
    
    # データを1行ずつ読み込む
    if ser.in_waiting > 0:
        try:
            line = ser.readline().decode('ascii', errors='replace').strip()
            print(f"受信生データ: {line}") # 受信した全ての行を表示
            
            if line.startswith('$GPRMC'):
                parts = line.split(',')
                # データが有効（'A'）
                if parts[2] == 'A' and len(parts) > 6:
                    try:
                        # 緯度
                        lat_val = float(parts[3])
                        lat_deg = int(lat_val / 100)
                        lat_min = lat_val - lat_deg * 100
                        current_latitude = round(lat_deg + lat_min / 60, 6)
                        if parts[4] == 'S':
                            current_latitude = -current_latitude

                        # 経度
                        lon_val = float(parts[5])
                        lon_deg = int(lon_val / 100)
                        lon_min = lon_val - lon_deg * 100
                        current_longitude = round(lon_deg + lon_min / 60, 6)
                        if parts[6] == 'W':
                            current_longitude = -current_longitude
                        
                        return True # 正しく取得
                    except ValueError:
                        print("GPRMCデータのパースに失敗 (ValueError)")
                        return False
            return False
        except Exception as e:
            print(f"シリアル読み込みエラー: {e}")
            return False
    return False

if __name__ == "__main__":
    print("GPSモジュールのテストを開始します...")
    print(f"ポート: {SERIAL_PORT}, ボーレート: {BAUD_RATE}")
    
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("GPSモジュールに接続しました。")
    except Exception as e:
        print(f"エラー: GPSモジュールに接続できませんでした: {e}")
        print("ポートが正しいか、dmesgコマンド等で確認してください。")
        sys.exit(1)

    print("GPSデータの受信待機中... (Ctrl+Cで終了)")

    try:
        while True:
            if get_gps_data(ser):
                print("\n--- 取得成功 ---")
                print(f"  緯度 (Latitude): {current_latitude}")
                print(f"  経度 (Longitude): {current_longitude}")
                print("------------------\n")
            
            # CPU負荷を抑える
            time.sleep(0.1) 
            
    except KeyboardInterrupt:
        print("\nテストを終了します。")
    finally:
        if ser:
            ser.close()
            print("シリアルポートを閉じました。")
