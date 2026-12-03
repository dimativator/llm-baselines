"""Export only the measured validation series and final receipts from the AdamW sweep."""
import base64
import gzip
import json
from pathlib import Path
root = Path("/home/jovyan/dimativator/swd-ramp-124m-20261202")
for stage in ("linear5","linear10","linear25","linear50","linear75","fixed10","fixed25"):
    rows = [json.loads(line) for line in (root/stage/"metrics.jsonl").read_text().splitlines()]
    result = {"stage":stage,"final":json.loads((root/stage/"done.json").read_text()),
              "points":[[r["step"],r["loss"],r["mean_eff_rank"]] for r in rows if r["event"]=="validation"]}
    print("ADAMW_SERIES "+base64.b64encode(gzip.compress(json.dumps(result).encode())).decode(),flush=True)
