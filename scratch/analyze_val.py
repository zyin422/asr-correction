import os
import json
import ssl
import re
import urllib.request
import urllib.parse
import http.cookiejar
import websocket

POD_ID = "437l4hpjowjpvi"
BASE_URL = f"https://{POD_ID}-8888.proxy.runpod.net"
WS_URL = f"wss://{POD_ID}-8888.proxy.runpod.net"
PASSWORD = "asr-correct-2026"

def get_client():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(cj),
        urllib.request.HTTPSHandler(context=ctx)
    )

    req = urllib.request.Request(f"{BASE_URL}/login", headers={"User-Agent": "Mozilla/5.0"})
    html = opener.open(req).read().decode("utf-8")
    xsrf = re.search(r'name=\"_xsrf\"\s+value=\"([^\"]+)\"', html).group(1)

    data = urllib.parse.urlencode({'_xsrf': xsrf, 'password': PASSWORD}).encode('utf-8')
    opener.open(urllib.request.Request(f"{BASE_URL}/login", data=data, headers={"User-Agent": "Mozilla/5.0"}))

    cookie_header = "; ".join([f"{c.name}={c.value}" for c in cj])
    return opener, xsrf, cookie_header

def main():
    opener, xsrf, cookie_header = get_client()

    req_k = urllib.request.Request(
        f"{BASE_URL}/api/kernels",
        data=json.dumps({"name": "python3"}).encode("utf-8"),
        headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json", "X-XSRFToken": xsrf},
        method="POST"
    )
    kernel_id = json.loads(opener.open(req_k).read().decode("utf-8"))["id"]

    ws = websocket.create_connection(
        f"{WS_URL}/api/kernels/{kernel_id}/channels?session_id=analyze_val",
        header=[f"Cookie: {cookie_header}"],
        origin=BASE_URL,
        sslopt={"cert_reqs": ssl.CERT_NONE}
    )

    check_code = """
import json
with open("/workspace/asr-correction/data/val_predictions.json", "r") as f:
    preds = json.load(f)

improved = [p for p in preds if p["wer_after"] < p["wer_before"]]
same = [p for p in preds if p["wer_after"] == p["wer_before"]]
worse = [p for p in preds if p["wer_after"] > p["wer_before"]]

print(f"Total samples: {len(preds)}")
print(f"Improved WER: {len(improved)} ({len(improved)/len(preds)*100:.1f}%)")
print(f"Same WER:     {len(same)} ({len(same)/len(preds)*100:.1f}%)")
print(f"Worse WER:    {len(worse)} ({len(worse)/len(preds)*100:.1f}%)")

print("\\nSample Improved Predictions:")
for p in improved[:5]:
    print("  ASR Input: ", p['hypothesis'])
    print("  Model Pred:", p['prediction'])
    print("  Truth:     ", p['ground_truth'])
    print()

print("\\nSample Worse Predictions:")
for p in worse[:5]:
    print("  ASR Input: ", p['hypothesis'])
    print("  Model Pred:", p['prediction'])
    print("  Truth:     ", p['ground_truth'])
    print()
"""

    msg = {
        "header": {"msg_id": "m7", "username": "u", "session": "s", "msg_type": "execute_request", "version": "5.3"},
        "parent_header": {}, "metadata": {},
        "content": {"code": check_code, "silent": False, "store_history": True, "user_expressions": {}, "allow_stdin": False}
    }

    ws.send(json.dumps(msg))

    while True:
        try:
            raw = ws.recv()
            if not raw: break
            res = json.loads(raw)
            mtype = res.get("msg_type")
            c = res.get("content", {})
            if mtype == "stream":
                print(c.get("text", ""), end="")
            elif mtype == "status" and c.get("execution_state") == "idle":
                if res.get("parent_header", {}).get("msg_id") == "m7": break
        except Exception as e:
            print("WS err:", e)
            break

    ws.close()

if __name__ == "__main__":
    main()
