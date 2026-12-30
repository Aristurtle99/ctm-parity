import time
import torch
import torch.nn.functional as F
import math
from data import make_bits, running_parity
from evaluate import all_strings
from model import CTM, ctm_loss
import sys

length = 16
steps = 16000
batch = 64
weight_seed = int(sys.argv[1])
data_seed = 67
lr = 0.001

def lr_scale(step):
    warm_up = min(1.0, (step + 1) / 200)
    cosine = 0.5 * (1 + math.cos(math.pi * min(step / steps, 1.0)))
    return warm_up * (0.01 + 0.99 * cosine)

def score(model, bits):
    # for every string, trust the tick the machine was surest about
    with torch.no_grad():
        answers, _ = model(bits)                                       # (strings, ticks, length, 2)
        targets = running_parity(bits)                                 # (strings, length)
        log = F.log_softmax(answers, dim=-1)
        entropy = -(log.exp() * log).sum(dim=-1).mean(dim=2)           # (strings, ticks)
        surest = entropy.argmin(dim=1)                                 # (strings,)
        rows = torch.arange(bits.shape[0])
        chosen = answers[rows, surest].argmax(dim=-1)                  # (strings, length), 0 or 1
        right = chosen == targets
    whole = right.all(dim=1).float().mean().item()                     # every bit right
    each = right.float().mean(dim=0)                                   # per position
    return whole, each


if __name__ == "__main__":
    torch.manual_seed(weight_seed)
    model = CTM(length=length, width=64, neurons=128, heads=4, memory=8, hidden=8, picks=16, ticks=20)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    g = torch.Generator()
    g.manual_seed(data_seed)

    start = time.time()
    for step in range(steps + 1):
        bits = make_bits(batch, length, g)
        targets = running_parity(bits)

        answers, weights = model(bits)
        loss = ctm_loss(answers, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)        # shrink any giant update
        optimizer.step()
        scheduler.step()

        if step % 1000 == 0:
            torch.save(model.state_dict(), f"checkpoints/ctm/steps/ctm_{length}bits_seed{weight_seed}_step{step}.pt")
        
        if step % 100 == 0:
            print(f"step {step}  loss {loss.item():.4f}  {time.time() - start:.0f}s")

    parts = all_strings(length).split(4096)
    results = [score(model, part) for part in parts]
    whole = sum(r[0] for r in results) / len(results)
    each = sum(r[1] for r in results) / len(results)
    print("whole strings right:", whole)
    print("per position:", each)

    torch.save(model.state_dict(), f"checkpoints/ctm/ctm_{length}bits_seed{weight_seed}.pt")