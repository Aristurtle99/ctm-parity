import os
import torch
import matplotlib.pyplot as plt
from data import make_bits
from model import CTM
from last_bits import last_bits_look

# check: only tick 9 looks at the last bits, so the late half must be 0
fake = torch.zeros(512, 20, 4, 16)
fake[:, 9, :, 14:16] = 0.5
early_max, late_max, early_mean, late_mean = last_bits_look(fake)
assert late_max == 0, "tick 9 is leaking into the late half"
assert abs(early_max - 0.1) < 0.0001, "the early half is wrong"

# whole 16-bit strings right, in percent, seeds 0 to 29
scores = [92.2, 99.9, 60.7, 99.2, 69.0, 96.6, 99.7, 98.8, 47.2, 99.4,
          99.7, 99.4, 45.3, 55.3, 93.2, 99.3, 30.2, 99.1, 99.5, 99.7,
          76.8, 99.8, 99.0, 96.5, 99.6, 98.5, 89.7, 99.9, 99.3, 94.2]

generator = torch.Generator().manual_seed(1)
bits = make_bits(512, 16, generator)

results = []
print("seed  score  early_max  late_max  early_mean  late_mean")
for seed in range(30):
    path = f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"
    if not os.path.exists(path):
        path = f"ctm_16bits_seed{seed}.pt"

    model = CTM(16, 64, 128, 4, 8, 8, 16, 20)
    model.load_state_dict(torch.load(path))
    model.eval()
    with torch.no_grad():
        answers, weights = model(bits)

    numbers = [value.item() for value in last_bits_look(weights)]
    results.append(numbers)
    print(f"{seed:4d}  {scores[seed]:5.1f}  {numbers[0]:9.3f}  {numbers[1]:8.3f}  {numbers[2]:10.3f}  {numbers[3]:9.3f}")

figure, axes = plt.subplots(1, 2, figsize=(14, 6))
panels = [("head that looks most (main)", 0, 1), ("average of the 4 heads", 2, 3)]
for axis, (title, early, late) in zip(axes, panels):
    for seed in range(30):
        passed = scores[seed] >= 95
        axis.scatter(results[seed][early], results[seed][late],
                     color="tab:blue" if passed else "tab:orange",
                     marker="o" if passed else "X", s=70)
        axis.annotate(str(seed), (results[seed][early], results[seed][late]),
                      xytext=(5, 5), textcoords="offset points", fontsize=9)
    axis.axvline(0.125, color="grey", linestyle="--", linewidth=1)
    axis.axhline(0.125, color="grey", linestyle="--", linewidth=1)
    axis.set_title(title)
    axis.set_xlabel("looking at bits 14 + 15, ticks 0 to 9")
    axis.set_ylabel("looking at bits 14 + 15, ticks 10 to 19")

figure.suptitle("blue circle = passes 95%, orange X = misses, dashed = looking evenly")
figure.tight_layout()
figure.savefig("plots/last_bits.png", dpi=130)