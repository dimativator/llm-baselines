"""One 1xC common anchor and nine matched continuations."""
import fcntl
import json
import hashlib
import os
from pathlib import Path
import sys
import threading
import time
import torch
import connectivity_experiment as e
from hyperball30_disk import DATA, ROOT, guard, watch

cfg = json.loads(Path(__file__).with_name('secant30_config.json').read_text())
ft = cfg['finetune']
pt = cfg['pretrain']

ANCHOR = ROOT.parent/'secant30m_20261203/adamw.pt'
DIGEST = '4502f195d3f8fb72f9dac82f6e0c9ec3288d0d1c6550a538904fa63b82074961'
TARGETS = (1000,2000,3000,4000,5000)
steps = round(pt['steps'] / 4)

def load_model(device):
    from types import SimpleNamespace
    model = e.Llama(SimpleNamespace(**cfg['model']))
    model.load_state_dict(torch.load(ANCHOR,map_location='cpu',weights_only=True))
    assert e.digest_model(model) == DIGEST
    return model.to(device)

@torch.no_grad()

def step_on_sphere(optimizer, matrices, radii):
    before = [p.clone() for p in matrices]
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    for p, old, radius in zip(matrices, before, radii):
        delta = p.sub(old)
        delta.mul_(radius * lr / delta.norm().clamp_min(1e-30))
        p.copy_(old.add_(delta))
        p.mul_(radius / p.norm().clamp_min(1e-30))



def train(target):
    stage = f'lambda_{target}'
    out = ROOT/stage
    if (out/'done.json').exists():
        return
    out.mkdir(exist_ok=True)
    metrics = out/'metrics.jsonl'
    if metrics.exists():
        metrics.rename(out/f'metrics.previous.{time.time_ns()}.jsonl')
    def log(event, **fields):
        row = dict(event=event,target=target,time=time.time(),**fields)
        print('METRIC',json.dumps(row,allow_nan=False),flush=True)
        with metrics.open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
    model = load_model('cuda')
    params = dict(model.named_parameters())
    matrices = [p for p in params.values() if p.ndim == 2]
    radii = [p.detach().norm() for p in matrices]
    train_data = e.Tokens(DATA/'train.bin',16,1024)
    val_data = e.Tokens(DATA/'val.bin',8,1024,2026)
    opt = e.AdamWSpectralL1Reg(params.values(),lr=ft['peak_lr'],betas=(.9,.95),weight_decay=0,svt_interval=0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,ft['peak_lr'],total_steps=steps,pct_start=.05,
        cycle_momentum=False,div_factor=100,final_div_factor=1)
    coef = 0.
    for step in range(steps+1):
        if step % 50 == 0 or step == steps:
            result = e.evaluate(model,val_data,False,16)
            rows = e.rank_summary(params)['matrices']
            weighted = sum(r['effective_rank']*r['full_rank'] for r in rows)/sum(r['full_rank'] for r in rows)
            error = max(abs((p.detach().norm()/r).item()-1) for p,r in zip(matrices,radii))
            log('validation',step=step,loss=result['loss'],weighted_rank=weighted,radius_error=error,coefficient=coef)
        if step == steps:
            break
        coef = target*step/(steps-1)
        for group in opt.param_groups:
            group['spectral_l1_reg_coef'] = coef
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        for micro in range(8):
            x,y = train_data.get((pt['steps']+step)*8+micro,'cuda')
            with e.precision(False):
                loss = model(x,y)['loss']/8
            loss.backward()
            loss_sum += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        step_on_sphere(opt,matrices,radii)
        sched.step()
        if step == 0 or (step+1)%20 == 0:
            log('train',step=step+1,loss=loss_sum,coefficient=coef)

    e.write_json(out/'done.json',dict(steps=steps,loss=result['loss'],weighted_rank=weighted,radius_error=error))

if __name__ == '__main__':
    guard(2_000_000)
    if sys.argv[1] == 'snapshot':
        for target in TARGETS:
            path = ROOT/f'lambda_{target}'/'metrics.jsonl'
            if path.exists():
                for line in path.read_text().splitlines():
                    if '"validation"' in line:
                        print('METRIC',line,flush=True)
    elif sys.argv[1] == 'inspect':
        load_model('cpu')
        print('PREFLIGHT_OK',DIGEST,flush=True)
    elif sys.argv[1] == 'train':
        ROOT.mkdir(exist_ok=True,parents=True)
        lock = (ROOT/'serial.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        threading.Thread(target=watch,daemon=True).start()
        for name,expected in e.DATA_HASHES.items():
            digest = hashlib.sha256()
            with (DATA/name).open('rb') as f:
                for chunk in iter(lambda:f.read(8<<20),b''):
                    digest.update(chunk)
            assert digest.hexdigest() == expected
        for target in TARGETS:
            train(target)
