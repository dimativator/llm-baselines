"""Restore the two verified shared corpus files before GPU training."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
import requests
from connectivity_guard import _probe

ROOT = Path("/workspace-SR006.nfs3/dimativator/spectral-wd-matched-tokenized")
REV = "88651c8d873261b060667ad8b6780bc84f7053bd"
FILES = {
    "train.bin": (7535855100, "5a4c532cf1a142834f918f509fc678c178d8edc0df70eaffecc93a955b2f98af"),
    "val.bin": (656938, "d3025934e78388200ace8ab058eef34a0dd5a0a3e961d08d637665f436c4996e"),
}

def guard(pending=0):
    for path in ["/", "/tmp", "/home/jovyan", "/workspace-SR006.nfs2", "/workspace-SR006.nfs3"]:
        row = _probe(path, path if path.startswith("/workspace") else "")
        row["ok"] = (row.get("available_bytes") or 0) > 5_000_000_000 + (pending if path == "/workspace-SR006.nfs3" else 0)
        print(row, flush=True)
        if not row["ok"]:
            os._exit(74)

def monitor():
    while True:
        time.sleep(30)
        guard()

def stage(name, size, expected):
    target = ROOT / name
    if target.exists():
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError("Existing shared corpus checksum mismatch: " + name)
        return
    guard(size)
    url = f"https://huggingface.co/datasets/DimaTivator/spectral-wd-matched-tokenized/resolve/{REV}/{name}"
    digest = hashlib.sha256()
    temp = None
    try:
        with requests.get(url, headers={"Authorization":"Bearer "+os.environ["HF_TOKEN"]},stream=True,timeout=90) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=ROOT,prefix=".hyperball-",delete=False) as out:
                temp = Path(out.name)
                for chunk in response.iter_content(8 << 20):
                    if out.tell()+len(chunk)>size:
                        raise ValueError("Unexpected corpus size")
                    out.write(chunk)
                    digest.update(chunk)
        if temp.stat().st_size != size or digest.hexdigest() != expected:
            raise RuntimeError("Downloaded corpus verification failed: " + name)
        os.link(temp, target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print("verified", name, expected, flush=True)

if __name__ == "__main__":
    guard()
    threading.Thread(target=monitor,daemon=True).start()
    ROOT.mkdir(parents=True,exist_ok=True)
    for name, (size, expected) in FILES.items():
        stage(name,size,expected)
