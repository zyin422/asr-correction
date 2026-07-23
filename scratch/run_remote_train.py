import re
import json
import ssl
import time
import urllib.request
import urllib.parse
import http.cookiejar
import websocket

POD_ID = "682c2q7u4bffwy"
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

def run_kernel_code(code_str):
    opener, xsrf, cookie_header = get_client()

    req = urllib.request.Request(
        f"{BASE_URL}/api/kernels",
        data=json.dumps({"name": "python3"}).encode("utf-8"),
        headers={
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/json",
            "X-XSRFToken": xsrf
        },
        method="POST"
    )
    resp = opener.open(req)
    kernel_info = json.loads(resp.read().decode("utf-8"))
    kernel_id = kernel_info["id"]

    ws_uri = f"{WS_URL}/api/kernels/{kernel_id}/channels?session_id=agent_session"
    ws = websocket.create_connection(
        ws_uri,
        header=[f"Cookie: {cookie_header}"],
        origin=BASE_URL,
        sslopt={"cert_reqs": ssl.CERT_NONE}
    )

    msg_id = "msg_001"
    msg = {
        "header": {
            "msg_id": msg_id,
            "username": "username",
            "session": "agent_session",
            "msg_type": "execute_request",
            "version": "5.3"
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code_str,
            "silent": False,
            "store_history": True,
            "user_expressions": {},
            "allow_stdin": False
        }
    }
    ws.send(json.dumps(msg))

    output_text = ""
    while True:
        try:
            res_raw = ws.recv()
            if not res_raw:
                break
            res = json.loads(res_raw)
            msg_type = res.get("msg_type")
            content = res.get("content", {})

            if msg_type == "stream":
                text = content.get("text", "")
                print(text, end="")
                output_text += text
            elif msg_type == "execute_result":
                data = content.get("data", {}).get("text/plain", "")
                print(data)
                output_text += data
            elif msg_type == "error":
                evalue = content.get("evalue", "")
                traceback = "\n".join(content.get("traceback", []))
                print(f"Error: {evalue}\n{traceback}")
                output_text += f"Error: {evalue}\n{traceback}"
            elif msg_type == "status" and content.get("execution_state") == "idle":
                if res.get("parent_header", {}).get("msg_id") == msg_id:
                    break
        except Exception as e:
            print("WS error/timeout:", e)
            break

    ws.close()
    return output_text

if __name__ == "__main__":
    code = """
import subprocess
print("Checking active python processes:")
!ps aux | grep train.py
print("\nChecking GPU usage:")
!nvidia-smi
"""
    run_kernel_code(code)
