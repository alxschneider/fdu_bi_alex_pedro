"""Small helper to deploy and run notebooks on Microsoft Fabric from the command line.

Auth comes from the Azure CLI (`az login`). Workspace/lakehouse ids are read from
environment variables so nothing tenant-specific is hard-coded in the repo:

    FABRIC_WORKSPACE_ID, FABRIC_LAKEHOUSE_ID, FABRIC_LAKEHOUSE_NAME

Usage:
    python tools/fabric.py deploy <notebook.ipynb> [display name]
    python tools/fabric.py run <display name>
    python tools/fabric.py ls [prefix under Files/]
    python tools/fabric.py get <path under Files/> <local path>
    python tools/fabric.py delete <display name>
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.fabric.microsoft.com/v1"
ONELAKE = "https://onelake.dfs.fabric.microsoft.com"

WS = os.environ.get("FABRIC_WORKSPACE_ID", "")
LH = os.environ.get("FABRIC_LAKEHOUSE_ID", "")
LH_NAME = os.environ.get("FABRIC_LAKEHOUSE_NAME", "")


def token(resource):
    out = subprocess.run(
        f'az account get-access-token --resource {resource} --query accessToken -o tsv',
        shell=True, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def call(method, url, body=None, resource="https://api.fabric.microsoft.com", raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Bearer " + token(resource))
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            payload = r.read()
            if raw:
                return r.status, dict(r.headers), payload
            return r.status, dict(r.headers), (json.loads(payload) if payload else None)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {url} -> {e.code}: {e.read().decode(errors='replace')}") from None


def wait_lro(headers, what, poll=5):
    """Follow a Fabric long-running operation until it finishes."""
    loc = headers.get("Location") or headers.get("location")
    if not loc:
        return None
    while True:
        time.sleep(poll)
        _, _, body = call("GET", loc)
        status = (body or {}).get("status")
        if status in ("Succeeded", "Completed"):
            return body
        if status in ("Failed", "Cancelled", "Deduped"):
            raise RuntimeError(f"{what} {status}: {json.dumps(body)[:2000]}")


def find_notebook(name):
    _, _, body = call("GET", f"{API}/workspaces/{WS}/notebooks")
    for it in body.get("value", []):
        if it["displayName"] == name:
            return it["id"]
    return None


def deploy(path, name=None):
    name = name or os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8") as fh:
        nb = json.load(fh)
    # Attach the default lakehouse so `spark.table(...)` and /lakehouse/default work.
    nb.setdefault("metadata", {})["dependencies"] = {"lakehouse": {
        "default_lakehouse": LH,
        "default_lakehouse_name": LH_NAME,
        "default_lakehouse_workspace_id": WS,
    }}
    # Fabric stores only code/markdown; local outputs would just bloat the payload.
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            c["outputs"], c["execution_count"] = [], None
    payload = base64.b64encode(json.dumps(nb).encode()).decode()
    definition = {"format": "ipynb", "parts": [
        {"path": "notebook-content.ipynb", "payload": payload, "payloadType": "InlineBase64"}]}
    nid = find_notebook(name)
    if nid:
        _, h, _ = call("POST", f"{API}/workspaces/{WS}/notebooks/{nid}/updateDefinition",
                       {"definition": definition})
        wait_lro(h, "updateDefinition")
        print("updated", name, nid)
    else:
        _, h, body = call("POST", f"{API}/workspaces/{WS}/notebooks",
                          {"displayName": name, "definition": definition})
        if not body:
            wait_lro(h, "create")
        nid = find_notebook(name)
        print("created", name, nid)
    return nid


def run(name, conf=None, poll=15):
    """Run a notebook. `conf` is an optional JSON object of Spark session settings,
    e.g. '{"spark.executor.instances": "2", "spark.dynamicAllocation.enabled": "false"}'."""
    nid = find_notebook(name)
    if not nid:
        raise SystemExit(f"notebook {name!r} not found")
    body = {}
    if conf:
        body = {"executionData": {"configuration": {"conf": json.loads(conf)}}}
    for attempt in range(15):
        t0 = time.time()
        _, h, _ = call("POST", f"{API}/workspaces/{WS}/items/{nid}/jobs/instances?jobType=RunNotebook", body)
        loc = h.get("Location") or h.get("location")
        print("job:", loc, flush=True)
        while True:
            time.sleep(poll)
            _, _, state = call("GET", loc)
            status = state.get("status")
            print(f"  {time.time() - t0:6.0f}s  {status}", flush=True)
            if status in ("Completed", "Failed", "Cancelled", "Deduped"):
                break
        if status == "Completed":
            return state
        reason = json.dumps(state.get("failureReason") or {})
        if "TooManyRequestsForCapacity" in reason:
            # A small capacity runs one Spark session at a time; the previous one may still be shutting down.
            print("  capacity busy, retrying in 2 minutes", flush=True)
            time.sleep(120)
            continue
        print(json.dumps(state, indent=2))
        raise SystemExit(1)
    raise SystemExit("capacity stayed busy")


def ls(prefix=""):
    q = urllib.parse.urlencode({"resource": "filesystem", "recursive": "true",
                                "directory": f"{LH}/Files/{prefix}".rstrip("/")})
    _, _, body = call("GET", f"{ONELAKE}/{WS}?{q}", resource="https://storage.azure.com")
    for p in body.get("paths", []):
        if p.get("isDirectory") != "true":
            print(f"{int(p.get('contentLength', 0)):>12,}  {p['name'].split('/Files/', 1)[1]}")


def get(remote, local):
    url = f"{ONELAKE}/{WS}/{LH}/Files/{urllib.parse.quote(remote)}"
    _, _, data = call("GET", url, resource="https://storage.azure.com", raw=True)
    os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
    with open(local, "wb") as fh:
        fh.write(data)
    print(f"{len(data):,} bytes -> {local}")


def pull(prefix, local_dir):
    """Download every file under Files/<prefix> into local_dir, keeping sub-folders."""
    q = urllib.parse.urlencode({"resource": "filesystem", "recursive": "true",
                                "directory": f"{LH}/Files/{prefix}".rstrip("/")})
    _, _, body = call("GET", f"{ONELAKE}/{WS}?{q}", resource="https://storage.azure.com")
    for p in body.get("paths", []):
        if p.get("isDirectory") == "true":
            continue
        remote = p["name"].split("/Files/", 1)[1]
        rel = remote[len(prefix):].lstrip("/")
        get(remote, os.path.join(local_dir, *rel.split("/")))


def delete(name):
    nid = find_notebook(name)
    if nid:
        call("DELETE", f"{API}/workspaces/{WS}/notebooks/{nid}")
        print("deleted", name)


if __name__ == "__main__":
    if not (WS and LH):
        raise SystemExit("set FABRIC_WORKSPACE_ID and FABRIC_LAKEHOUSE_ID first")
    cmd, args = sys.argv[1], sys.argv[2:]
    {"deploy": deploy, "run": run, "ls": ls, "get": get, "pull": pull, "delete": delete}[cmd](*args)
