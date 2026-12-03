"""Apply the requested stop and remove only the shared R2 anchor."""
import fcntl
import json
import os
from pathlib import Path
import stat
import time

root = Path("/home/jovyan/dimativator/swd-optimizers-124m-20261203-r2")
assert root.resolve(strict=True) == root
with (root/"cleanup.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    (root/"STOP").touch()
    deleted = []
    for name in ("adamw.pt", "adamw.part"):
        path = root/name
        if not os.path.lexists(path):
            continue
        info = path.lstat()
        assert stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        path.unlink()
        deleted.append(dict(name=name,bytes=info.st_size))
    remaining = [p.name for p in root.iterdir() if p.suffix in (".pt",".part")]
    assert not remaining
    receipt = dict(timestamp=time.time(),deleted=deleted,remaining=remaining)
    (root/"user_stop_cleanup.json").write_text(json.dumps(receipt))
    print("USER_STOP_VERIFIED",json.dumps(receipt),flush=True)
