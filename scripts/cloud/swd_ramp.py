"""One common 1xC AdamW anchor and seven matched spectral continuations."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

os.environ.update(CONNECTIVITY_MODEL_SIZE="124m", XDG_CACHE_HOME="/tmp/swd-ramp-cache",
                  TIKTOKEN_CACHE_DIR="/tmp/swd-ramp-tiktoken", HF_HOME="/tmp/swd-ramp-hf")
import requests
import torch
import connectivity_experiment as e
from connectivity_guard import _probe

ROOT = Path("/home/jovyan/dimativator/swd-optimizers-124m-20261203")
EXPECTED = "dcc2314d6bdbc8889a535742fdf0fa5a7348e5a536de7e214f26e8c93e03e7fb"
ANCHOR = ROOT / "adamw.pt"
BRANCHES = ["linear5", "linear10", "linear25", "linear50", "linear75", "fixed10", "fixed25"]
STAGE = sys.argv[1]
EXTENSIONS = [f"{kind}_{schedule}" for kind in ("sign", "muon")
              for schedule in (BRANCHES + (["linear1", "linear3"] if kind == "muon" else []))]
assert STAGE in ["anchor", *EXTENSIONS]
EXTENDED = STAGE in EXTENSIONS
SCHEDULE = STAGE.split("_")[-1]
OUT = ROOT / STAGE
STEPS = 18858 if STAGE == "anchor" else 5000

def log(event, **kw):
    row = dict(event=event, stage=STAGE, timestamp=time.time(), **kw)
    print(json.dumps(row, allow_nan=False), flush=True)
    with (OUT / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")

def guard(pending=0):
    for path in ["/home/jovyan", "/workspace-SR006.nfs2", "/tmp", "/"]:
        row = _probe(path, path if path.startswith("/workspace") else "")
        free = row.get("available_bytes")
        if free is None:
            log("disk_unknown", probe=row)
            continue
        if free <= 5_000_000_000 + (pending if path == "/home/jovyan" else 0):
            print("DISK_STOP", STAGE, json.dumps(row), flush=True)
            (ROOT / "STOP").touch()
            if free < 5_000_000_000 and path == "/home/jovyan" and ROOT.resolve() == ROOT:
                for f in [ANCHOR, ROOT/"adamw.part"]:
                    if f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1:
                        f.unlink()
                        print("EMERGENCY_DELETE", f, _probe(path), flush=True)
                        if (_probe(path).get("available_bytes") or 0) > 5_000_000_000:
                            break
            os._exit(74)
        with (OUT / "disk.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
    if (ROOT / "STOP").exists():
        os._exit(74)

def watch():
    while True:
        guard()
        time.sleep(30)

def corpus(name):
    path = Path("/workspace-SR006.nfs3/dimativator/spectral-wd-matched-tokenized") / name
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(8<<20), b""):
                digest.update(chunk)
    else:
        path = Path("/tmp") / name
        url = "https://huggingface.co/datasets/DimaTivator/spectral-wd-matched-tokenized/resolve/88651c8d873261b060667ad8b6780bc84f7053bd/" + name
        with requests.get(url, headers={"Authorization":"Bearer "+os.environ["HF_TOKEN"]}, stream=True, timeout=90) as r:
            r.raise_for_status()
            with path.open("wb") as dst:
                for chunk in r.iter_content(8<<20):
                    digest.update(chunk)
                    dst.write(chunk)
    if digest.hexdigest() != e.DATA_HASHES[name]:
        raise RuntimeError("Data hash mismatch for " + name)
    return path

def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True)
    lock = (OUT/"worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT/"done.json").exists():
        raise RuntimeError("Stage already completed")
    threading.Thread(target=watch, daemon=True).start()
    if EXTENDED:
        anchor_dir = ROOT / "anchor"
        ready = anchor_dir / "done.json"
        log("waiting_for_anchor", expected_sha256=EXPECTED)
        while not ready.exists():
            if (anchor_dir / "hash_mismatch.json").exists() or (ROOT / "STOP").exists():
                raise RuntimeError("Anchor replay stopped before verified weights became available")
            with (anchor_dir / "worker.lock").open("r") as anchor_lock:
                try:
                    fcntl.flock(anchor_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    if not ready.exists():
                        raise RuntimeError("Anchor worker exited without verified weights")
            time.sleep(15)
    torch.set_num_threads(4)
    model = e.make_model(False)
    params = dict(model.named_parameters())
    count = sum(p.numel() for p in params.values())
    assert count == 123587328
    dense = STAGE == "anchor"
    if not dense:
        anchor_info = json.loads((ROOT/"anchor/done.json").read_text())
        weights = torch.load(ANCHOR, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(weights[n])
        del weights
        assert e.digest_model(model) == anchor_info["weight_sha256"] == EXPECTED
    log("start", gpu=torch.cuda.get_device_name(), initial_sha256=e.digest_model(model))
    train = e.Tokens(corpus("train.bin"),16,1024)
    val = e.Tokens(corpus("val.bin"),8,1024,2026)
    groups = [{**g,"params":[params[n] for n in g["params"]]} for g in model.get_parameter_group_specs(model.config)]
    if dense:
        opt = torch.optim.AdamW(groups, lr=.001, betas=(.9,.95), weight_decay=.1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt,.001,total_steps=STEPS,pct_start=1985/STEPS,
            anneal_strategy="cos",cycle_momentum=False,div_factor=100,final_div_factor=1)
    elif EXTENDED:
        if STAGE.startswith("sign_"):
            from optim.sign import Signum
            class MomentumSign(Signum):
                def _init_state(self, example, state=None):
                    state = super()._init_state(example, state)
                    state["momentum_buffer"].zero_()
                    return state
            opt = MomentumSign(list(params.values()), lr=.0001, momentum=.9, dampening=.9)
        else:
            from optim.muon import Muon
            opt = Muon(list(params.values()), lr=.0001, adamw_lr=.0001,
                       momentum=.95, nesterov=True, ns_steps=5, adamw_betas=(.9,.95), adamw_wd=0)
        maximum = float(SCHEDULE.removeprefix("fixed").removeprefix("linear"))
    else:
        opt = e.AdamWSpectralL1Reg(groups,lr=.0001,betas=(.9,.95),weight_decay=0,svt_interval=0)
        maximum = float(STAGE.removeprefix("fixed").removeprefix("linear"))
    coef = 0.
    for step in range(STEPS+1):
        if step % (500 if dense else 100) == 0 or step == STEPS:
            result = e.evaluate(model,val,False,16)
            ranks = e.rank_summary(params)
            log("validation", step=step, loss=result["loss"], tokens=result["tokens"],
                mean_eff_rank=ranks["mean_effective_rank"], coefficient=coef)
        if step == STEPS:
            break
        if not dense:
            coef = maximum if SCHEDULE.startswith("fixed") else maximum*step/(STEPS-1)
            for group in opt.param_groups:
                group["spectral_l1_reg_coef"] = coef
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0.
        for micro in range(8):
            x,y = train.get(((0 if dense else 18858)+step)*8+micro,"cuda")
            with e.precision(False):
                loss = model(x,y)["loss"]/8
            loss.backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        if EXTENDED and coef > 0:
            with torch.no_grad():
                for p in params.values():
                    if p.ndim == 2:
                        p.add_(e.zeropower_via_newtonschulz5(p, 5), alpha=-.0001*coef)
        if dense:
            sched.step()
        if step == 0 or (step+1)%20 == 0:
            log("train",step=step+1,loss=total,coefficient=coef)
    info = dict(step=STEPS,weight_sha256=e.digest_model(model),loss=result["loss"],
                mean_eff_rank=ranks["mean_effective_rank"])
    if dense:
        if info["weight_sha256"] != EXPECTED:
            log("hash_mismatch", expected=EXPECTED, **info)
            e.write_json(OUT/"hash_mismatch.json",info)
            raise RuntimeError("Replayed weights differ from the original anchor")
        guard(4*count+16_000_000)
        with (ROOT/"adamw.part").open("xb") as f:
            torch.save({n:p.detach().cpu() for n,p in params.items()},f)
        (ROOT/"adamw.part").rename(ANCHOR)
    e.write_json(OUT/"done.json",info)
    if not dense:
        with (ROOT/"cleanup.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if all((ROOT/s/"done.json").is_file() for s in (EXTENSIONS if EXTENDED else BRANCHES)) and ANCHOR.exists():
                size = ANCHOR.stat().st_size
                ANCHOR.unlink()
                e.write_json(ROOT/("optimizer-cleanup.json" if EXTENDED else "cleanup.json"),dict(deleted=str(ANCHOR),bytes=size,remaining=list(map(str,ROOT.glob("*.pt")))))
                log("cleanup",bytes=size,remaining=len(list(ROOT.glob("*.pt"))))
    log("complete",**info)

if __name__ == "__main__":
    main()
