import torch
import matplotlib.pyplot as plt

results = torch.load("lock_results.pt")      # (30, 16, 21)
assert (results[:, :, 20] > 0).all(), "some copies are missing from the results"

figure, axes = plt.subplots(5, 6, figsize=(18, 14), sharex=True, sharey=True)
for seed in range(30):
    bits_found = []
    lock_ticks = []
    for bit in range(16):
        for tick in range(21):
            if results[seed, bit, tick:].min() >= 0.9:
                bits_found.append(bit)
                lock_ticks.append(tick)
                break
    axis = axes[seed // 6, seed % 6]
    axis.plot(bits_found, lock_ticks, marker="o")
    axis.set_title(f"copy {seed}")
    axis.set_xlim(-0.5, 15.5)
    axis.set_ylim(-0.5, 20.5)
    axis.grid(alpha=0.3)

figure.supxlabel("bit (0 to 15)")
figure.supylabel("tick when it is locked in")
figure.tight_layout()
figure.savefig("plots/lock.png", dpi=120)