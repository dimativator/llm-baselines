"""One independent Adam + spectral WD + Hyperball pretraining run."""
import argparse
import hashlib
import os
from pathlib import Path
import threading
import time
import json

os.environ["CONNECTIVITY_MODEL_SIZE"] = "124m"
import torch
import connectivity_experiment as e
from connectivity_guard import _probe

DATA = Path("/workspace-SR006.nfs3/dimativator/spectral-wd-matched-tokenized")
ROOT = Path("/home/jovyan/dimativator/hyperball-swd-124m-20261203")
STEPS = 18858


def guard():
    for path in ["/", "/tmp", "/home/jovyan", "/workspace-SR006.nfs2", "/workspace-SR006.nfs3"]:
        row = _probe(path, path if path.startswith("/workspace") else "")
        row["ok"] = (row.get("available_bytes") or 0) > 5_000_000_000
        print("DISK_GUARD", json.dumps(row), flush=True)
        if not row["ok"]:
            os._exit(74)


def watch():
    while True:
        time.sleep(30)
        guard()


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


def main(coef):
    guard()
    threading.Thread(target=watch, daemon=True).start()
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("Missing W&B credentials")
    os.environ["WANDB_MODE"] = "online"
    for name, expected in e.DATA_HASHES.items():
        digest = hashlib.sha256()
        with (DATA / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Dataset checksum mismatch: {name}")
    torch.set_num_threads(4)
    model = e.make_model(False)
    params = dict(model.named_parameters())
    assert sum(p.numel() for p in params.values()) == 123587328
    matrices = [p for p in params.values() if p.ndim == 2]
    radii = [p.detach().norm() for p in matrices]
    train = e.Tokens(DATA / "train.bin", 16, 1024)
    val = e.Tokens(DATA / "val.bin", 8, 1024, 2026)
    opt = e.AdamWSpectralL1Reg(params.values(), lr=.001, betas=(.9, .95),
                               weight_decay=0, spectral_l1_reg_coef=coef, svt_interval=0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, .001, total_steps=STEPS, pct_start=1985/STEPS, anneal_strategy="cos",
        cycle_momentum=False, div_factor=100, final_div_factor=1)
    label = f"lambda_{coef:g}"
    (ROOT / label).mkdir(parents=True, exist_ok=False)
    rec = e.Recorder(ROOT, label, dict(coefficient=coef, seed=0, data_seed=1337,
                     steps=STEPS, warmup_steps=1985, peak_lr=.001, batch=128,
                     sequence_length=1024, hyperball="all 2D parameters, initial radius"), False)
    for step in range(STEPS + 1):
        if step % 200 == 0 or step == STEPS:
            loss = e.evaluate(model, val, False, 16)["loss"]
            ranks = e.rank_summary(params)
            error = max((p.detach().norm() / r - 1).abs().item() for p, r in zip(matrices, radii))
            rec.log(dict(step=step, val_loss=loss, mean_eff_rank=ranks["mean_effective_rank"],
                         max_relative_radius_error=error))
        if step == STEPS:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0.
        for micro in range(8):
            x, y = train.get(step * 8 + micro, "cuda")
            with e.precision(False):
                loss = model(x, y)["loss"] / 8
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        lr = opt.param_groups[0]["lr"]
        step_on_sphere(opt, matrices, radii)
        sched.step()
        if step == 0 or (step + 1) % 20 == 0:
            rec.log(dict(step=step + 1, train_loss=total, lr=lr))
    rec.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("coefficient", type=float, choices=[.1, .3, .5, .7, 1., 3., 5.])
    main(parser.parse_args().coefficient)
