import requests
import base64

# ★あなたのサーバーのURLに書き換えてください
SERVER_URL = "https://technofarmer.sakura.ne.jp/experiman_reverset/api.php?action=report"
# ※実際のドメインに合わせてください

# 画像を文字列に変換する関数（テスト用）
# 同じフォルダに test.jpg という画像を用意するか、
# ない場合はこの行をコメントアウトして image_base64 を空文字にしてください
def get_image_b64():
    try:
        with open("test.jpg", "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except:
        return "" # 画像がなければ空で送る

payload = {
    "lat": 35.6812,
    "lon": 139.7671,
    "image_base64": get_image_b64() # 画像データ
}

print("送信中...")
try:
    res = requests.post(SERVER_URL, json=payload)
    print("サーバーからの返事:", res.text)
except Exception as e:
    print("エラー:", e)
