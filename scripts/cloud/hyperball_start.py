"""Relay startup failures to the campaign's W&B project when Cloud logs are unavailable."""
import base64
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import uuid

worker = Path(__file__).with_name("hyperball_swd_124m.py")
tail = collections.deque(maxlen=18)
with subprocess.Popen([sys.executable, "-u", str(worker), *sys.argv[1:]], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("DISK_GUARD") or "Error" in line or "Exception" in line:
            tail.append(line.rstrip()[:800])
    code = process.wait()
if code:
    key = os.environ["WANDB_API_KEY"]
    query = """mutation($input:UpsertBucketInput!){upsertBucket(input:$input){bucket{name}}}"""
    fields = dict(name=uuid.uuid4().hex[:12], entityName="andrey", modelName="ns_weights",
                  displayName="Hyperball startup λ=" + sys.argv[1], groupName="hyperball-startup-20261203",
                  description=("exit=" + str(code) + "\n" + "\n".join(tail)).replace(key, "[redacted]"))
    request = urllib.request.Request(os.environ["WANDB_BASE_URL"] + "/graphql",
            data=json.dumps(dict(query=query, variables={"input":fields})).encode(),
            headers={"Content-Type":"application/json","Authorization":"Basic " +
                     base64.b64encode(("api:"+key).encode()).decode()})
    with urllib.request.urlopen(request, timeout=20) as response:
        print(response.read().decode(), flush=True)
sys.exit(code)
