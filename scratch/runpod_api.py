"""Minimal RunPod GraphQL client for the ASR pipeline (ephemeral infra glue).

Lives in scratch/ — NOT a shipped script. Loads secrets from .env, never logs the
API key. Uses stdlib only (no requests dependency).
"""
import json
import os
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
_env = (ROOT / ".env").read_text() if (ROOT / ".env").exists() else ""
for _line in _env.splitlines():
    s = _line.strip()
    if s and not s.startswith("#") and "=" in s:
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

API_KEY = os.environ.get("RUNPOD_API_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
URL = "https://api.runpod.io/graphql?api_key=" + urllib.parse.quote(API_KEY)


def have_keys():
    return bool(API_KEY) and bool(HF_TOKEN)


def gql(query, variables=None, timeout=30):
    payload = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(
        URL, data=payload,
        headers={
            "Content-Type": "application/json",
            # RunPod sits behind Cloudflare; the default Python urllib UA is
            # blocked (CF 1010). Use a conventional UA.
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0 Safari/537.36",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:400]}")
    if "errors" in out and out["errors"]:
        raise RuntimeError("GraphQL errors: " + json.dumps(out["errors"])[:600])
    return out.get("data")


if __name__ == "__main__":
    print("keys loaded:", have_keys(),
          f"(RUNPOD_API_KEY len={len(API_KEY)}, HF_TOKEN len={len(HF_TOKEN)})")
    # 1) auth check + enumerate entry points (compact, no secrets)
    data = gql("{ __schema { queryType { fields { name } } mutationType { fields { name } } } }")
    q = [f["name"] for f in data["__schema"]["queryType"]["fields"]]
    m = [f["name"] for f in data["__schema"]["mutationType"]["fields"]]
    print("\nQUERY entry points:")
    for n in sorted(q):
        print("  ", n)
    print("\nMUTATION entry points:")
    for n in sorted(m):
        print("  ", n)
