"""Inspect on CPU, or run the missing continuations on one allocated GPU."""
from pathlib import Path
from types import SimpleNamespace
import json
import math
import subprocess
import sys
import torch
import connectivity_experiment as e
from secant30_disk import ROOT, guard

cfg = json.loads(Path(__file__).with_name('secant30_config.json').read_text())
ft = cfg['finetune']
guard(140_000_000)
if (ROOT/'STOP').exists():
    raise RuntimeError('Campaign STOP marker present')
anchor = ROOT/'adamw.pt'
if not anchor.is_file():
    print('ANCHOR_MISSING', anchor, flush=True)
    sys.exit(2)
model = e.Llama(SimpleNamespace(**cfg['model']))
model.load_state_dict(torch.load(anchor, map_location='cpu', weights_only=True))
digest = e.digest_model(model)
assert digest == '4502f195d3f8fb72f9dac82f6e0c9ec3288d0d1c6550a538904fa63b82074961'
del model
print('ANCHOR_VERIFIED', digest, anchor.stat().st_size, flush=True)
for method in ('secant', 'fixed'):
    for target in ft[method+'_targets']:
        stage = method + str(target)
        done = ROOT/stage/'done.json'
        if not done.exists() and sys.argv[1] == 'train':
            subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('secant30_train.py')),stage,'serial'],check=True)
        if done.exists():
            result = json.loads(done.read_text())
            assert result['steps'] == ft['steps_per_run'] and all(math.isfinite(result[k]) for k in ('loss','weighted_rank'))
            print('BRANCH_DONE',stage,json.dumps(result),flush=True)
        else:
            print('BRANCH_PENDING',stage,flush=True)
