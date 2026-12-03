"""Verify the persisted terminal receipts without accessing checkpoint contents."""
import json
from pathlib import Path
from datetime import datetime, timezone

root = Path('/home/jovyan/dimativator/swd-optimizers-124m-20261203')
row = json.loads((root/'anchor/hash_mismatch.json').read_text())
assert row['step'] == 18858
assert len(row['weight_sha256']) == 64
assert row['weight_sha256'] != 'dcc2314d6bdbc8889a535742fdf0fa5a7348e5a536de7e214f26e8c93e03e7fb'
assert not any((root/name).exists() for name in ['adamw.pt','adamw.part','anchor/done.json','STOP'])
for path in root.glob('*_*/metrics.jsonl'):
    assert all(json.loads(line)['event'] not in ['train','validation','complete'] for line in path.read_text().splitlines())
print(json.dumps(row),flush=True)
