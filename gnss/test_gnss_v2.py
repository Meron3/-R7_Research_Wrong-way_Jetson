import time
from gpsd import connect, get_current

try:
    print("gpsd サービスに接続します...")
    # gpsdのデフォルトポートに接続
    connect()
    print("接続成功。GPSデータの受信待機中... (Ctrl+Cで終了)")
    print("---")

    while True:
        # gpsdから最新の情報を取得
        packet = get_current()
        
        # 'lat' (緯度) と 'lon' (経度) が含まれているか確認
        if packet.lat is not None and packet.lon is not None:
            print(f"緯度: {packet.lat}, 経度: {packet.lon}")
            print(f"高度: {packet.alt} m, 速度: {packet.hspeed} m/s")
            print(f"衛星数: {packet.sats}")
            print("---")
        else:
            # 衛星を捕捉できていない場合
            print("位置情報(Fix)を待機中...")
            
        time.sleep(1.0)

except KeyboardInterrupt:
    print("\n終了します。")
except Exception as e:
    print(f"\nエラーが発生しました: {e}")
    print("gpsd サービスが起動しているか確認してください (sudo systemctl status gpsd)")
