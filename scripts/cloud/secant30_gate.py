"""Verify common anchor on shared storage immediately before submitting branches."""
import hashlib
import json
import torch
from secant30_disk import ROOT, guard
guard(140_000_000)
info = json.loads((ROOT/'anchor/done.json').read_text())
assert info['steps'] == 4583
state = torch.load(ROOT/'adamw.pt', map_location='cpu', weights_only=True)
print('ANCHOR_READY', json.dumps(info), 'bytes', (ROOT/'adamw.pt').stat().st_size, flush=True)
