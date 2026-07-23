import os
import re
import json
import ssl
import time
import urllib.request
import urllib.parse
import http.cookiejar
import websocket

API_KEY = os.environ.get("RUNPOD_API_KEY", "")
POD_ID = "437l4hpjowjpvi"
GRAPHQL_URL = f"https://api.runpod.io/graphql?api_key={API_KEY}"
BASE_URL = f"https://{POD_ID}-8888.proxy.runpod.net"
WS_URL = f"wss://{POD_ID}-8888.proxy.runpod.net"
PASSWORD = "asr-correct-2026"

def check_pod_ready():
    query = """
    query {
      myself {
        pods {
          id
          desiredStatus
          runtime {
            uptimeInSeconds
            ports {
              ip
              privatePort
              publicPort
              type
            }
          }
        }
      }
    }
    """
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=json.dumps({"query": query}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "RunPod-Client/1.0"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            pods = res.get("data", {}).get("myself", {}).get("pods", [])
            for p in pods:
                if p.get("id") == POD_ID and p.get("runtime") is not None:
                    return True
    except Exception as e:
        pass
    return False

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

def create_remote_dir(opener, xsrf, remote_path):
    url = f"{BASE_URL}/api/contents/{remote_path}"
    payload = json.dumps({'type': 'directory'}).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            'User-Agent': 'Mozilla/5.0',
            'Content-Type': 'application/json',
            'X-XSRFToken': xsrf
        },
        method='PUT'
    )
    try:
        opener.open(req)
    except Exception:
        pass

def upload_file(opener, xsrf, remote_path, local_file_path):
    with open(local_file_path, "r", encoding="utf-8") as f:
        content = f.read()

    url = f"{BASE_URL}/api/contents/{remote_path}"
    payload = json.dumps({
        'content': content,
        'format': 'text',
        'type': 'file'
    }).encode('utf-8')

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            'User-Agent': 'Mozilla/5.0',
            'Content-Type': 'application/json',
            'X-XSRFToken': xsrf
        },
        method='PUT'
    )
    resp = opener.open(req)
    print(f"Uploaded {local_file_path} -> {remote_path} (Status: {resp.status})")

def run_remote_script(code_str):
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
    print(f"Created remote execution kernel: {kernel_id}")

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

    print("--- Remote Output Stream ---")
    while True:
        try:
            res_raw = ws.recv()
            if not res_raw:
                break
            res = json.loads(res_raw)
            msg_type = res.get("msg_type")
            content = res.get("content", {})

            if msg_type == "stream":
                print(content.get("text", ""), end="")
            elif msg_type == "execute_result":
                print(content.get("data", {}).get("text/plain", ""))
            elif msg_type == "error":
                evalue = content.get("evalue", "")
                tb = "\n".join(content.get("traceback", []))
                print(f"Error: {evalue}\n{tb}")
            elif msg_type == "status" and content.get("execution_state") == "idle":
                if res.get("parent_header", {}).get("msg_id") == msg_id:
                    print("\n--- End of Output ---")
                    break
        except Exception as e:
            print("WS error:", e)
            break

    ws.close()

def main():
    print(f"Waiting for L40S pod ({POD_ID}) runtime to become ready...")
    attempts = 0
    while not check_pod_ready():
        attempts += 1
        print(f"[{attempts}] Container image downloading on pod host... waiting 10s")
        time.sleep(10)

    print("\nPod is LIVE! Authenticating and uploading codebase...")
    opener, xsrf, cookie_header = get_client()

    create_remote_dir(opener, xsrf, "workspace/asr-correction")
    create_remote_dir(opener, xsrf, "workspace/asr-correction/scripts")
    create_remote_dir(opener, xsrf, "workspace/asr-correction/data")

    files_to_sync = [
        ("scripts/train.py", "workspace/asr-correction/scripts/train.py"),
        ("scripts/asr_sft_tokenize.py", "workspace/asr-correction/scripts/asr_sft_tokenize.py"),
        ("scripts/evaluate.py", "workspace/asr-correction/scripts/evaluate.py"),
        ("scripts/calculate_semscore.py", "workspace/asr-correction/scripts/calculate_semscore.py"),
        ("scripts/extract_acoustic_phonemes.py", "workspace/asr-correction/scripts/extract_acoustic_phonemes.py"),
        ("scripts/acoustic_phonemes.py", "workspace/asr-correction/scripts/acoustic_phonemes.py"),
        ("data/train.jsonl", "workspace/asr-correction/data/train.jsonl"),
        ("data/val.jsonl", "workspace/asr-correction/data/val.jsonl"),
    ]

    for local_p, remote_p in files_to_sync:
        if os.path.exists(local_p):
            upload_file(opener, xsrf, remote_p, local_p)

    print("\nCodebase synced! Executing training on NVIDIA L40S...")
    train_cmd = """
import os
os.chdir('/workspace/asr-correction')
print("Installing training requirements...")
!pip install -q "transformers>=4.43.0,<4.48.0" trl peft bitsandbytes accelerate datasets editdistance g2p-en bert-score

print("Starting Llama-3.1-8B-Instruct SFT Fine-Tuning v2...")
!python3 scripts/train.py
"""
    run_remote_script(train_cmd)

if __name__ == "__main__":
    main()
