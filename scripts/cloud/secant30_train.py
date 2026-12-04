"""One 1xC common anchor and nine matched continuations."""
import fcntl
import json
import math
from pathlib import Path
import sys
import threading
import time
import torch
import connectivity_experiment as e
from secant30_disk import DATA, ROOT, guard, watch

cfg = json.loads(Path(__file__).with_name('secant30_config.json').read_text())
ft = cfg['finetune']
pt = cfg['pretrain']
branches = {kind + str(target): (kind, target) for kind in ('fixed', 'secant')
            for target in ft[kind + '_targets']}
stage = sys.argv[1]
dense = stage == 'anchor'
if not dense and stage not in branches:
    raise ValueError(stage)
out = ROOT / stage

def log(event, **fields):
    row = json.dumps(dict(event=event, stage=stage, time=time.time(), **fields), allow_nan=False)
    print(row, flush=True)
    with (out / 'metrics.jsonl').open('a') as f:
        f.write(row + '\n')

def train():
    guard(140_000_000)
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not dense and sys.argv[2:] == ['serial']:
        if (out/'done.json').exists():
            return
        metrics = out/'metrics.jsonl'
        if metrics.exists():
            metrics.rename(out/f'metrics.previous.{time.time_ns()}.jsonl')
    if (out/'done.json').exists() or (out/'metrics.jsonl').exists():
        raise RuntimeError('Existing attempt requires inspection')
    threading.Thread(target=watch, daemon=True).start()
    import hashlib
    for name, expected in e.DATA_HASHES.items():
        with (DATA/name).open('rb') as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(8<<20), b''):
                digest.update(chunk)
        assert digest.hexdigest() == expected
    from types import SimpleNamespace
    torch.manual_seed(pt['seed'])
    model = e.Llama(SimpleNamespace(**cfg['model'])).cuda()
    params = dict(model.named_parameters())
    assert sum(p.numel() for p in params.values()) == cfg['parameters']
    if not dense:
        anchor_info = json.loads((ROOT/'anchor/done.json').read_text())
        model.load_state_dict(torch.load(ROOT/'adamw.pt', weights_only=True, map_location='cpu'))
        assert e.digest_model(model) == anchor_info['sha256']
    train_data = e.Tokens(DATA/'train.bin', 16, 1024)
    val_data = e.Tokens(DATA/'val.bin', 8, 1024, 2026)
    groups = [{**g, 'params':[params[n] for n in g['params']]} for g in model.get_parameter_group_specs(model.config)]
    if dense:
        steps = pt['steps']
        opt = torch.optim.AdamW(groups, lr=pt['lr'], betas=(.9,.95), weight_decay=.1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, pt['lr'], total_steps=steps,
            pct_start=pt['warmup_steps']/steps, cycle_momentum=False, div_factor=100, final_div_factor=1)
    else:
        steps = ft['steps_per_run']
        kind, target = branches[stage]
        opt = e.AdamWSpectralL1Reg(groups, lr=ft['peak_lr'], betas=(.9,.95), weight_decay=0, svt_interval=0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, ft['peak_lr'], total_steps=steps,
            pct_start=.05, cycle_momentum=False, div_factor=100, final_div_factor=1)
    prev = None
    coef = 0.
    log('start', steps=steps, initial_sha256=e.digest_model(model))
    for step in range(steps+1):
        if step % (500 if dense else 50) == 0 or step == steps:
            result = e.evaluate(model,val_data,False,16)
            rows = e.rank_summary(params)['matrices']
            weighted = sum(r['effective_rank']*r['full_rank'] for r in rows)/sum(r['full_rank'] for r in rows)
            log('validation',step=step, loss=result['loss'], weighted_rank=weighted, coefficient=coef)
        if step == steps:
            break
        if not dense:
            j = step*ft['stages']//steps
            if kind == 'secant' and (not step or j != (step-1)*ft['stages']//steps):
                with torch.no_grad():
                    latest = [p.detach().clone() for p in params.values()]
                    if prev is not None:
                        for p,old in zip(params.values(),prev):
                            p.add_(p-old, alpha=ft['secant_multiplier'])
                    prev = latest
            coef = target if kind == 'fixed' else target*(j+1)/ft['stages']
            for group in opt.param_groups:
                group['spectral_l1_reg_coef'] = coef
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.
        for micro in range(8):
            x,y = train_data.get(((0 if dense else pt['steps'])+step)*8+micro,'cuda')
            with e.precision(False):
                loss = model(x,y)['loss']/8
            loss.backward()
            loss_sum += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 0 or (step+1)%20 == 0:
            log('train',step=step+1,loss=loss_sum,coefficient=coef)
    info = dict(sha256=e.digest_model(model),steps=steps,loss=result['loss'],weighted_rank=weighted)
    if dense:
        guard(140_000_000)
        with (ROOT/'adamw.part').open('xb') as f:
            torch.save(model.state_dict(),f)
        (ROOT/'adamw.part').rename(ROOT/'adamw.pt')
    e.write_json(out/'done.json',info)
    log('complete',**info)

if __name__ == '__main__':
    train()
