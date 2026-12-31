import torch
import torch.nn as nn

def last_bits_look(weights):
    last_two_bits = weights[:,:,:,14:16]                # (strings, ticks, heads, 2)
    last_two_sum = last_two_bits.sum(dim=-1)            # (strings, ticks, heads)
    string_average = last_two_sum.mean(dim=0)           # (ticks, heads)

    early_ticks = string_average[:10,:]                 # ticks 0 to 9: (10, heads)
    late_ticks = string_average[10:,:]                  # ticks 10 to 19: (10, heads)

    early_per_head = early_ticks.mean(dim=0)            # (heads,)
    late_per_head = late_ticks.mean(dim=0)              # (heads,)

    early_biggest_head = early_per_head.max()
    late_biggest_head = late_per_head.max()

    early_head_average = early_per_head.mean()
    late_head_average = late_per_head.mean()

    return early_biggest_head, late_biggest_head, early_head_average, late_head_average

if __name__ == "__main__":                              # only when this file is run directly, not when imported
    fake = torch.full((512, 20, 4, 16), 1/16)
    print(last_bits_look(fake))
