import os
import torch
from data import make_bits, running_parity
from model import CTM

generator = torch.Generator().manual_seed(3)
bits = make_bits(1024, 16, generator)
targets = running_parity(bits)
results = torch.zeros(30, 16, 21)      # copy, bit, tick the grey starts (20 = never)


def run_grey(model, bit, start_tick):
    plus = model.bit_embed(torch.ones(1, 16))
    minus = model.bit_embed(-torch.ones(1, 16))
    grey = (plus + minus) / 2
    counter = {"tick": 0}

    def swap(module, inputs):
        tick = counter["tick"]
        counter["tick"] = tick + 1
        if tick >= start_tick:
            query, bit_vectors = inputs
            bit_vectors = bit_vectors.clone()
            bit_vectors[:, bit, :] = grey[:, bit, :]
            return query, bit_vectors

    hook = model.attention.register_forward_pre_hook(swap)
    answers, weights = model(bits)
    hook.remove()

    log = torch.log_softmax(answers, dim=-1)
    entropy = -(log.exp() * log).sum(dim=-1).mean(dim=2)
    surest = entropy.argmin(dim=1)
    guesses = answers[torch.arange(len(bits)), surest].argmax(dim=-1)
    return (guesses == targets).float().mean(dim=0)      # (16,)


for seed in range(30):
    path = f"checkpoints/ctm/ctm_16bits_seed{seed}.pt"
    if not os.path.exists(path):
        path = f"ctm_16bits_seed{seed}.pt"
    model = CTM(16, 64, 128, 4, 8, 8, 16, 20)
    model.load_state_dict(torch.load(path))
    model.eval()
    with torch.no_grad():
        for bit in range(16):
            for start_tick in range(21):
                right = run_grey(model, bit, start_tick)
                results[seed, bit, start_tick] = right[bit]   # the first answer that needs this bit
    torch.save(results, "lock_results.pt")
    print(f"copy {seed} done")