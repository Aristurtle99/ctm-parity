import os
import torch
from data import make_bits, running_parity
from model import CTM

generator = torch.Generator().manual_seed(2)
bits = make_bits(8192, 16, generator)
targets = running_parity(bits)
last_two = [14, 15]
early = range(0, 10)
late = range(10, 20)


def run_grey(model, blind_ticks):
    plus = model.bit_embed(torch.ones(1, 16))
    minus = model.bit_embed(-torch.ones(1, 16))
    grey = (plus + minus) / 2                      # (1, 16, 64)
    counter = {"tick": 0}

    # runs just before attention on every tick, and swaps in the grey bits
    def swap(module, inputs):
        tick = counter["tick"]
        counter["tick"] = tick + 1
        if tick in blind_ticks:
            query, bit_vectors = inputs
            bit_vectors = bit_vectors.clone()
            bit_vectors[:, last_two, :] = grey[:, last_two, :]
            return query, bit_vectors

    hook = model.attention.register_forward_pre_hook(swap)
    answers, weights = model(bits)
    hook.remove()
    return answers, weights


def report(name, answers, weights, ticks):
    log = torch.log_softmax(answers, dim=-1)
    entropy = -(log.exp() * log).sum(dim=-1).mean(dim=2)
    surest = entropy.argmin(dim=1)
    guesses = answers[torch.arange(len(bits)), surest].argmax(dim=-1)
    right = (guesses == targets).float().mean(dim=0) * 100
    line = " ".join(f"{value:4.0f}" for value in right.tolist())

    # the head that looks most, during the blind ticks
    looks = weights[:, list(ticks)].mean(dim=(0, 1))   # (heads, 16)
    on_last = looks[:, 14:16].sum(dim=-1).max()
    on_next = looks[:, 12:14].sum(dim=-1).max()
    print(f"{name:8s} {line}   looks at 14+15: {on_last:.3f}   at 12+13: {on_next:.3f}")


for seed, ticks in [(25, early), (1, early), (17, late), (22, late)]:
    path = f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"
    if not os.path.exists(path):
        path = f"ctm_16bits_seed{seed}.pt"
    model = CTM(16, 64, 128, 4, 8, 8, 16, 20)
    model.load_state_dict(torch.load(path))
    model.eval()

    print(f"\ncopy {seed}, blind on ticks {ticks[0]} to {ticks[-1]}")
    with torch.no_grad():
        report("normal", *model(bits), ticks)
        report("hidden", *model(bits, hide=last_two, blind_ticks=ticks), ticks)
        report("grey", *run_grey(model, ticks), ticks)