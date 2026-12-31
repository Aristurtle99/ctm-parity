import os
import torch
import matplotlib.pyplot as plt
from data import make_bits
from model import CTM

generator = torch.Generator().manual_seed(1)
bits = make_bits(512, 16, generator)

for first_seed in [0, 10, 20]:
    figure, axes = plt.subplots(10, 4, figsize=(12, 26))
    for row in range(10):
        seed = first_seed + row
        path = f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"
        if not os.path.exists(path):
            path = f"ctm_16bits_seed{seed}.pt"

        model = CTM(16, 64, 128, 4, 8, 8, 16, 20)
        model.load_state_dict(torch.load(path))
        model.eval()
        with torch.no_grad():
            answers, weights = model(bits)

        picture = weights.mean(dim=0)   # (ticks, heads, length)
        for head in range(4):
            axis = axes[row, head]
            axis.imshow(picture[:, head, :], vmin=0, vmax=0.5, aspect="auto")
            axis.set_title(f"seed {seed}, head {head}")
            axis.set_xlabel("bit")
            axis.set_ylabel("tick")

    figure.tight_layout()
    figure.savefig(f"plots/heads_{first_seed}to{first_seed + 9}.png", dpi=110)
    plt.close(figure)