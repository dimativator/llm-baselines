"""Read-only snapshot of campaign metrics on the shared home mount."""
from pathlib import Path
import json
root = Path("/home/jovyan/dimativator/swd-optimizers-124m-20261203-r2")
for path in sorted(root.glob("*/metrics.jsonl")):
    rows = []
    for line in path.read_text().splitlines():
        try: rows.append(json.loads(line))
        except ValueError: pass
    for row in rows:
        if row["event"] in ["validation","complete","cleanup"] or row in rows[-2:]:
            print(json.dumps(row))
    disk = path.with_name("disk.jsonl")
    if disk.exists():
        for line in disk.read_text().splitlines()[-4:]: print(line)
