"""Verify the restored corpus reader, optimizer step and rank metric on CPU."""
import torch
from hyperball_swd_124m import DATA, guard, step_on_sphere, e

guard()
torch.set_num_threads(2)
for name in e.DATA_HASHES:
    reader = e.Tokens(DATA / name, 1, 16)
    x, y = reader.get(0, "cpu")
    assert x.shape == y.shape == (1, 16)
model = e.make_model(True)
params = dict(model.named_parameters())
weights = [p for p in params.values() if p.ndim == 2]
radii = [p.detach().norm() for p in weights]
optimizer = e.AdamWSpectralL1Reg(params.values(), lr=.001, spectral_l1_reg_coef=.5)
# Fit the real token IDs into the smoke model's smaller vocabulary.
output = model(x % model.config.vocab_size, y % model.config.vocab_size)
output["loss"].backward()
step_on_sphere(optimizer, weights, radii)
assert all(torch.allclose(p.norm(), r, rtol=2e-6) for p,r in zip(weights,radii))
rank = e.rank_summary(params)["mean_effective_rank"]
assert rank > 0 and torch.isfinite(output["loss"])
print("CPU_SMOKE_OK", output["loss"].item(), rank, flush=True)
