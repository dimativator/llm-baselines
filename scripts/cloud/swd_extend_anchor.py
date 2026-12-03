"""Retain the existing inode for the requested follow-up, synchronized with cleanup."""
import fcntl
import json
import os
from pathlib import Path
root = Path("/home/jovyan/dimativator/swd-ramp-124m-20261202")
with (root/"cleanup.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    anchor = root/"adamw.pt"
    target = root/"optimizer-anchor.pt"
    if anchor.is_file() and not target.exists():
        os.link(anchor,target)
    print(json.dumps(dict(retained=target.is_file(),cleanup=(root/"cleanup.json").read_text() if (root/"cleanup.json").exists() else None)),flush=True)
    for p in ("/home/jovyan","/workspace-SR006.nfs2","/tmp"):
        s=os.statvfs(p)
        print(p,s.f_bavail*s.f_frsize,flush=True)
    if not target.is_file():
        assert (root/"cleanup.json").is_file(), "Missing checkpoint without cleanup receipt"
        raise SystemExit(42)
