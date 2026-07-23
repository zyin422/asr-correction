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
        f"{WS_URL}/api/kernels/{kernel_id}/channels?session_id=test_decoding",
        header=[f"Cookie: {cookie_header}"],
        origin=BASE_URL,
        sslopt={"cert_reqs": ssl.CERT_NONE}
    )

    test_code = """
import os, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

os.chdir("/workspace/asr-correction")

base_model_id = "meta-llama/Llama-3.1-8B-Instruct"
adapter_path = "qlora_output"

tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

with open("data/val.jsonl", "r") as f:
    samples = [json.loads(line) for line in f]

out_lines = ["--- Testing Pure Greedy Decoding ---"]
for idx in range(10):
    sample = samples[idx]
    prompt = sample["prompt"]
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_len = inputs.input_ids.shape[1]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            eos_token_id=[tokenizer.eos_token_id, 128009],
            pad_token_id=tokenizer.pad_token_id,
        )
    
    pred_tokens = outputs[0][input_len:]
    pred_text = tokenizer.decode(pred_tokens, skip_special_tokens=True).strip()
    out_lines.append(f"Sample {idx}:")
    out_lines.append(f"  ASR Input:    {prompt.split('### Best-hypothesis:\\n')[1].split('\\n\\n')[0]}")
    out_lines.append(f"  Ground Truth: {sample['completion'].replace('<|eot_id|>', '').strip()}")
    out_lines.append(f"  Model Output: {pred_text}\\n")

with open("test_results.txt", "w") as f:
    f.write("\\n".join(out_lines))
print("Wrote test_results.txt successfully.")
"""

    msg = {
        "header": {"msg_id": "m5", "username": "u", "session": "s", "msg_type": "execute_request", "version": "5.3"},
        "parent_header": {}, "metadata": {},
        "content": {"code": test_code, "silent": False, "store_history": True, "user_expressions": {}, "allow_stdin": False}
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
                if res.get("parent_header", {}).get("msg_id") == "m5": break
        except Exception as e:
            print("WS err:", e)
            break

    ws.close()

if __name__ == "__main__":
    main()
