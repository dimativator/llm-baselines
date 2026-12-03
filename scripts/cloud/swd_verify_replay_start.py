"""Confirm a real optimizer step and emit its metrics from shared storage."""
import json
import time
from pathlib import Path

root = Path("/home/jovyan/dimativator/swd-optimizers-124m-20261203-r2")
path = root/"anchor"/"metrics.jsonl"
for _ in range(120):
    if (root/"STOP").exists():
        raise SystemExit("Disk stop recorded")
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row["event"] == "train" and row["step"] >= 1:
                print(line, flush=True)
                disk = path.with_name("disk.jsonl")
                if disk.exists():
                    print("\n".join(disk.read_text().splitlines()[-4:]),flush=True)
                raise SystemExit(0)
    time.sleep(10)
raise SystemExit("No optimizer step observed during verification")
