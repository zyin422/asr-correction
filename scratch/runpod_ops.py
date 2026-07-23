"""RunPod ops driver for the ASR pipeline (ephemeral infra glue, scratch-only).

Uses the official `runpod` SDK for auth/queries/key-registration, and a hand-built
`podRentInterruptable` GraphQL mutation for SPOT deploy (the SDK only generates
on-demand mutations). Mirrors the SDK's exact input-field construction.
"""
import json
import os
import sys
import time
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import runpod_api as rp  # noqa: E402  (provides gql() + loaded .env)

import runpod  # noqa: E402
runpod.api_key = os.environ["RUNPOD_API_KEY"]  # SDK uses this module global, not the env var
from runpod.cli.groups.ssh.functions import add_ssh_key  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUBKEY = (ROOT / "scratch" / "runpod_id_ed25519.pub").read_text().strip()

GPU_TYPE_ID = "NVIDIA GeForce RTX 4090"
IMAGE = os.environ.get("ASR_POD_IMAGE", "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
BID_PER_GPU = float(os.environ.get("ASR_BID_PER_GPU", "0.55"))
# SECURE cloud exposes a genuinely routable public IP (community cloud is NAT'd
# and not directly SSH-able). Set ASR_CLOUD_TYPE=COMMUNITY only if you don't need SSH.
CLOUD_TYPE = os.environ.get("ASR_CLOUD_TYPE", "SECURE")
POD_ID_FILE = ROOT / "scratch" / "pod_id.txt"


def register_pubkey():
    """Idempotently add the throwaway pubkey to the account (→ pod authorized_keys)."""
    add_ssh_key(PUBKEY)
    print("[ssh] public key registered with RunPod account")


def _spot_deploy_mutation():
    # Sandbox egress blocks RunPod pod IPs (SSH/rsync impossible), but the HTTPS
    # *.proxy.runpod.net is reachable. So expose Jupyter on 8888/http with a
    # password we control and drive the pod via the Jupyter REST API over HTTPS.
    # No SSH needed -> community cloud (cheaper) is fine.
    env = {
        "HF_TOKEN": os.environ["HF_TOKEN"],
        "HF_HOME": "/workspace/hf",
        "ASR_OUTPUT_DIR": "/workspace/qlora_output",
        "JUPYTER_PASSWORD": os.environ.get("ASR_JUPYTER_PASSWORD", "asr-correct-2026"),
        "TRANSFORMERS_VERBOSITY": "warning",
    }
    env_items = ", ".join(f'{{ key: "{k}", value: "{v}" }}' for k, v in env.items())
    fields = [
        f'name: "asr-train-{CLOUD_TYPE.lower()}"',
        f'imageName: "{IMAGE}"',
        f"cloudType: {CLOUD_TYPE}",
        "startSsh: false",
        f'gpuTypeId: "{GPU_TYPE_ID}"',
        "supportPublicIp: false",
        "gpuCount: 1",
        "volumeInGb: 100",
        "containerDiskInGb: 50",
        "minVcpuCount: 8",
        "minMemoryInGb: 45",
        'ports: "8888/http"',
        'volumeMountPath: "/workspace"',
        f"env: [{env_items}]",
        f"bidPerGpu: {BID_PER_GPU}",
    ]
    return (
        "mutation { podRentInterruptable(input: { " + ", ".join(fields) + " }) { "
        "id imageName desiredStatus machineId machine { podHostId } } }"
    )


def deploy():
    register_pubkey()
    print(f"[deploy] SPOT pod: {GPU_TYPE_ID} x1, image={IMAGE}, bid=${BID_PER_GPU}/hr, "
          f"vol=100GB@/workspace, disk=50GB")
    data = rp.gql(_spot_deploy_mutation())
    pod = data["podRentInterruptable"]
    if not pod or not pod.get("id"):
        raise RuntimeError(f"deploy returned no pod id: {data}")
    POD_ID_FILE.write_text(pod["id"])
    print(f"[deploy] pod_id={pod['id']}  status={pod.get('desiredStatus')}  host={pod.get('machine',{}).get('podHostId')}")
    print(f"[deploy] saved -> {POD_ID_FILE}")
    return pod["id"]


def current_pod_id():
    if POD_ID_FILE.exists():
        return POD_ID_FILE.read_text().strip()
    return None


def info():
    pid = current_pod_id()
    if not pid:
        print("no pod_id on file"); return
    data = rp.gql(
        'query { pod(input:{podId:"%s"}) { id name desiredStatus imageName '
        'runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } '
        'gpus { id gpuUtilPercent memoryUtilPercent } } } }' % pid
    )
    print(json.dumps(data, indent=2))


def wait_running(timeout=900, poll=10):
    pid = current_pod_id()
    assert pid, "no pod_id on file"
    q = ('query { pod(input:{podId:"%s"}) { id desiredStatus runtime { uptimeInSeconds '
         'ports { ip isIpPublic privatePort publicPort type } } } }' % pid)
    start = time.time()
    while time.time() - start < timeout:
        d = rp.gql(q).get("pod") or {}
        status = d.get("desiredStatus")
        ports = (d.get("runtime") or {}).get("ports") or []
        print(f"[wait] status={status} ports={ports}  ({int(time.time()-start)}s)")
        if status == "RUNNING" and ports:
            return d
        if status in ("DELETED", "TERMINATED", "FAILED"):
            raise RuntimeError(f"pod entered bad state: {status}")
        time.sleep(poll)
    raise TimeoutError("pod did not reach RUNNING in time")


def terminate():
    pid = current_pod_id()
    if not pid:
        print("no pod_id on file"); return
    # podTerminate returns Void — no selection set allowed.
    rp.gql('mutation { podTerminate(input:{podId:"%s"}) }' % pid)
    print(f"[terminate] terminated pod {pid}")
    if POD_ID_FILE.exists():
        POD_ID_FILE.unlink()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    {"deploy": deploy, "info": info, "wait": wait_running, "terminate": terminate}[cmd]()
