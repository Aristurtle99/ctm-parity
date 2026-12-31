import os
import torch
from data import make_bits, running_parity
from model import CTM

generator = torch.Generator().manual_seed(2)
bits = make_bits(8192, 16, generator)
targets = running_parity(bits)

early = range(0, 10)
late = range(10, 20)
always = range(0, 20)

tests = [
    ("normal",                None,     ()),
    ("A: hide 14,15 early",   [14, 15], early),
    ("B: hide 14,15 late",    [14, 15], late),
    ("C: hide 14,15 always",  [14, 15], always),
    ("D: hide 6,7 always",    [6, 7],   always),
]

for seed in [25, 1, 17, 22]:
    path = f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"
    if not os.path.exists(path):
        path = f"ctm_16bits_seed{seed}.pt"
    model = CTM(16, 64, 128, 4, 8, 8, 16, 20)
    model.load_state_dict(torch.load(path))
    model.eval()

    print(f"\ncopy {seed}: percent right for answers 1 to 16")
    for name, hide, blind_ticks in tests:
        with torch.no_grad():
            answers, weights = model(bits, hide=hide, blind_ticks=blind_ticks)

        # use each string's surest tick, the same as in training
        log = torch.log_softmax(answers, dim=-1)
        entropy = -(log.exp() * log).sum(dim=-1).mean(dim=2)   # (strings, ticks)
        surest = entropy.argmin(dim=1)                         # (strings,)
        rows = torch.arange(len(bits))
        guesses = answers[rows, surest].argmax(dim=-1)         # (strings, 16)

        right = (guesses == targets).float().mean(dim=0) * 100
        line = " ".join(f"{value:4.0f}" for value in right.tolist())
        print(f"{name:22s} {line}   surest tick {surest.float().mean():.1f}")