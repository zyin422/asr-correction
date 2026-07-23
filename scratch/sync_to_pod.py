import os
import re
import json
import ssl
import urllib.request
import urllib.parse
import http.cookiejar

POD_ID = "437l4hpjowjpvi"
BASE_URL = f"https://{POD_ID}-8888.proxy.runpod.net"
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

    return opener, xsrf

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
    except Exception as e:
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

def main():
    opener, xsrf = get_client()
    print("Connected to RunPod Jupyter API!")

    # Ensure remote dirs exist
    create_remote_dir(opener, xsrf, "workspace/asr-correction")
    create_remote_dir(opener, xsrf, "workspace/asr-correction/scripts")
    create_remote_dir(opener, xsrf, "workspace/asr-correction/data")

    files_to_sync = [
        ("scripts/train.py", "workspace/asr-correction/scripts/train.py"),
        ("scripts/asr_sft_tokenize.py", "workspace/asr-correction/scripts/asr_sft_tokenize.py"),
        ("scripts/evaluate_phoneme_model_fast.py", "workspace/asr-correction/scripts/evaluate_phoneme_model_fast.py"),
        ("scripts/calculate_semscore_offline.py", "workspace/asr-correction/scripts/calculate_semscore_offline.py"),
        ("scripts/extract_acoustic_phonemes.py", "workspace/asr-correction/scripts/extract_acoustic_phonemes.py"),
        ("scripts/acoustic_phonemes.py", "workspace/asr-correction/scripts/acoustic_phonemes.py"),
        ("data/train.jsonl", "workspace/asr-correction/data/train.jsonl"),
        ("data/val.jsonl", "workspace/asr-correction/data/val.jsonl"),
    ]

    for local_p, remote_p in files_to_sync:
        if os.path.exists(local_p):
            upload_file(opener, xsrf, remote_p, local_p)
        else:
            print(f"Warning: {local_p} not found locally.")

    print("\nSync completed successfully!")

if __name__ == "__main__":
    main()
