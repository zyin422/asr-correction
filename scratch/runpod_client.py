import os
import re
import json
import ssl
import urllib.request
import urllib.parse
import http.cookiejar

POD_ID = "212bqutxxw3y9a"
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

    # 1. GET /login
    req = urllib.request.Request(f"{BASE_URL}/login", headers={"User-Agent": "Mozilla/5.0"})
    html = opener.open(req).read().decode("utf-8")
    xsrf = re.search(r'name=\"_xsrf\"\s+value=\"([^\"]+)\"', html).group(1)

    # 2. POST /login
    data = urllib.parse.urlencode({'_xsrf': xsrf, 'password': PASSWORD}).encode('utf-8')
    opener.open(urllib.request.Request(f"{BASE_URL}/login", data=data, headers={"User-Agent": "Mozilla/5.0"}))

    return opener, xsrf

def upload_file(opener, xsrf, remote_path, local_content):
    url = f"{BASE_URL}/api/contents/{remote_path}"
    payload = json.dumps({
        'content': local_content,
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
    return resp.status

def create_directory(opener, xsrf, remote_path):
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
        resp = opener.open(req)
        return resp.status
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    opener, xsrf = get_client()
    print("Authenticated successfully with RunPod Jupyter server!")
