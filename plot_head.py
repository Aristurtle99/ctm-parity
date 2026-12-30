import torch
import matplotlib.pyplot as plt

from data import make_bits
from model import CTM

g = torch.Generator()
g.manual_seed(1)
bits = make_bits(512, 16, g)

fig, axes = plt.subplots(10, 4, figsize=(14, 30), sharex=True, sharey=True)
for seed in range(10):
    model = CTM(length=16, width=64, neurons=128, heads=4, memory=8, hidden=8, picks=16, ticks=20)
    model.load_state_dict(torch.load(f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"))
    with torch.no_grad():
        _, weights = model(bits)                      # (strings, ticks, heads, length)
    picture = weights[0]                              # one string only: (ticks, heads, length)
    for head in range(4):
        ax = axes[seed, head]
        ax.imshow(picture[:, head].numpy(), aspect="auto", vmin=0, vmax=0.5)
        ax.set_title(f"seed {seed}, head {head}")

plt.tight_layout()
plt.savefig("heads_one_string.png", dpi=100)
