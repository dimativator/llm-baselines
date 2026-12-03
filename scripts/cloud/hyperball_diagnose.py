"""Read-only CPU inspection of the original five Hyperball jobs."""
from pathlib import Path
import base64
import json
import os
import re
import urllib.request
from connectivity_guard import _probe

jobs = (
    "25c30f6a-4b1e-4a0e-9331-0d59806d141b", "8462e4e0-c934-4b1f-a985-b6e8a75db339",
    "d464dda0-ab3d-46cf-baa7-d6cef44adace", "bb66132d-9531-4841-a343-75f93462ba23",
    "3045165d-a0f0-409a-ab11-43d03f6efd0a",
)
output = {}
for path in ["/", "/tmp", "/home/jovyan", "/home/jovyan/mlsub-logs",
             "/workspace-SR006.nfs2", "/workspace-SR006.nfs3",
             "/home/jovyan/shares/SR006.nfs2", "/home/jovyan/shares/SR006.nfs3"]:
    info = _probe(path, path if "nfs" in path else "")
    output[path] = info
for root in [Path("/home/jovyan/mlsub-logs"), Path("/home/jovyan/shares/SR006.nfs2/mlsub-logs")]:
    for job in jobs:
        directory = root / ("lm-mpi-job-" + job)
        if directory.is_dir():
            for path in directory.rglob("*"):
                if not path.is_file() or path.is_symlink():
                    continue
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 100000))
                    log = stream.read().decode(errors="replace")
                lines = [line[:600] for line in log.splitlines() if
                         re.search(r'DISK_GUARD|(?:Error|Exception):|No space left|not mounted|fatal:|exit code', line)
                         and not re.search("access_token|hf_token|hf_[A-Za-z0-9]{12,}|api_key|authorization|password|https?://",line,re.I)]
                output[str(path)] = lines[-8:]
description = json.dumps(output)[:25000]
print(description, flush=True)
query = "mutation($input:UpsertBucketInput!){upsertBucket(input:$input){bucket{name}}}"
fields = dict(name="inspect-hyperball-dec03",entityName="andrey",modelName="ns_weights",
              displayName="Hyperball worker disk and exit diagnostics",groupName="hyperball-startup-20261203",
              notes=description, summaryMetrics=json.dumps(output))
key=os.environ["WANDB_API_KEY"]
req=urllib.request.Request(os.environ["WANDB_BASE_URL"]+"/graphql",
    data=json.dumps(dict(query=query,variables={"input":fields})).encode(),
    headers={"Content-Type":"application/json","Authorization":"Basic "+base64.b64encode(("api:"+key).encode()).decode()})
print(urllib.request.urlopen(req,timeout=30).read().decode())
