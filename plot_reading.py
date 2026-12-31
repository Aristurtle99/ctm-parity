import torch
import matplotlib.pyplot as plt

from data import make_bits
from model import CTM

g = torch.Generator()
g.manual_seed(1)
bits = make_bits(512, 16, g)

fig, axes = plt.subplots(2, 5, figsize=(18, 8), sharex=True, sharey=True)
for seed, ax in enumerate(axes.flat):
    model = CTM(length=16, width=64, neurons=128, heads=4, memory=8, hidden=8, picks=16, ticks=20)
    model.load_state_dict(torch.load(f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"))
    with torch.no_grad():
        _, weights = model(bits)                      # (strings, ticks, heads, length)
    picture = weights.mean(dim=0).mean(dim=1)         # average the strings, then the heads: (ticks, length)
    ax.imshow(picture.numpy(), aspect="auto")
    ax.set_title(f"seed {seed}")
    ax.set_xlabel("bit")
    ax.set_ylabel("tick")

plt.tight_layout()
plt.savefig("plots/reading.png", dpi=150)
