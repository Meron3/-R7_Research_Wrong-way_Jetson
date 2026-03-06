import time
from gpsd import connect, get_current
import json

try:
    print("gpsd サービスに接続します...")
    connect()
    print("接続成功。GPSデータの受信待機中... (Ctrl+Cで終了)")
    print("---")

    while True:
        # gpsdから最新の情報を取得
        packet = get_current()
        
        # 衛星を捕捉(Fix)しているか確認
        # packet.mode == 0 : データなし
        # packet.mode == 1 : Fixなし
        # packet.mode == 2 : 2D Fix
        # packet.mode == 3 : 3D Fix
        
        if packet.mode >= 2:
            print("\n--- GPSデータ (Fixあり) ---")
            
            # packetオブジェクトが持つ全ての属性を辞書として取得
            all_data = packet.__dict__
            
            # 見やすくJSON形式で表示
            # indent=4 でキレイに整形します
            print(json.dumps(all_data, indent=4, ensure_ascii=False))
            
            print("--------------------------")
        else:
            print(f"位置情報(Fix)を待機中... (Mode: {packet.mode})")
            
        # 1秒待機
        time.sleep(0.05)

except KeyboardInterrupt:
    print("\n終了します。")
except Exception as e:
    print(f"\nエラーが発生しました: {e}")
    print("gpsd サービスが起動しているか確認してください (sudo systemctl status gpsd)")
