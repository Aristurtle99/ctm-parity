# ctm-parity

I trained the same small network 30 times on the same data, changing only the random starting weights. Most copies learned to read their input backwards. Some read it forwards, and some do both.

This repo is me trying to work out what each kind is doing inside.

![When each copy takes in each bit](plots/lock.png)

*One panel per copy. Left to right is the bit's position, and height is the step ("tick") by which the copy has taken that bit in. Falling lines read backwards, rising lines read forwards.*

## The setup

**The task is running parity.** The network gets 16 bits, each +1 or -1. For every position it has to say whether the number of -1s so far is even (0) or odd (1).

| | | | | |
| --- | --- | --- | --- | --- |
| bits | +1 | -1 | -1 | +1 |
| answers | 0 | 1 | 0 | 0 |

**The network is a small Continuous Thought Machine (CTM)**, a design by [Sakana AI](https://pub.sakana.ai/ctm/) ([paper](https://arxiv.org/abs/2505.05522)). It sees all the bits at once and thinks for 20 ticks. On every tick it chooses which bits to look at.

Sakana showed that some of their parity models read forwards and others backwards. I wanted to know how each kind works, and why a copy ends up as one or the other.

## What I've found so far

**1. The copies fall into three groups.**

| Reading order | Copies | Get at least 95% of strings fully right |
| --- | --- | --- |
| Backwards | 18 | 7 |
| Forwards | 6 | 6 |
| Backwards, then back to the last bits | 6 | 6 |

Scores are on all 65,536 possible 16-bit strings.

**2. The copies that fail barely look at the last two bits.** All 11 of them read backwards, and their mistakes are almost all in the last one or two answers. I guessed this from the first 10 copies and wrote it down before plotting the other 20.

**3. The looking is really used.** I made the last two bits unreadable, either in the first half of the ticks or in the second half, in four copies:

| Copy | When it looks at the last bits | Last answer, normal | Unreadable when it looks |
| --- | --- | --- | --- |
| 1 | early | 100% | 51% |
| 25 | early | 99% | 50% |
| 17 | late | 99% | 52% |
| 22 | late | 99% | 51% |

50% is a coin flip. The first 14 answers stayed at 99 to 100%.

## How I measure the reading order

I replace one bit with a "grey" version, halfway between +1 and -1, from some tick onwards. If the answer for that position still comes out right, the copy had already taken the bit in. Doing this for every bit and every tick gives the picture at the top.

My first try hid the bits from attention completely. That broke answers that don't even depend on those bits, which looked exciting for about six minutes. It turned out that hiding a bit pushes the attention onto its neighbours, and that was doing the damage. Grey bits leave the attention where it was, so I use those now.

## What I don't know yet

- What a copy keeps in its memory while it reads, especially a backwards one. It sees bit 1 last, and every answer needs bit 1.
- Why a copy picks one order, and how early in training that happens.
- Whether Sakana's full-size models work the same way.

These are small models on a toy task, and result 3 was only tested on four copies that I picked because they were clear cases.

## Run it

```
python -m venv .venv
source .venv/bin/activate
pip install torch matplotlib

python train_ctm.py 0      # train the copy with starting-weight seed 0, about 11 minutes on a MacBook
python lock_test.py        # measure the reading order, needs all 30 copies
python plot_lock.py        # draw the picture at the top
```

The trained copies aren't in the repo. Run `train_ctm.py` with seeds 0 to 29 to make them, and put the final files in `checkpoints/`.

| File | What it does |
| --- | --- |
| `model.py` | the CTM and its loss |
| `data.py` | makes the bits and the right answers |
| `train_ctm.py` | trains one copy |
| `last_bits.py` | measures how much a copy looks at the last two bits |
| `my_blind_test.py` | hides the last two bits and sees what breaks |
| `grey_test.py` | makes the last two bits grey instead, and sees what breaks |
| `lock_test.py` | finds the tick when each bit is taken in |
| `plot_*.py` | draw the pictures in `plots/` |
| `checks.py` | tests for the model |
| `rnn.py`, `look.py`, `break_it.py` | a warm-up on a plain RNN |

## Who did what

I wrote the model's pieces, the attention measure, the option to hide bits and the blind test, and came up with the idea that failing copies don't look enough at the last bits. Claude (an AI model) wrote the main loop, the training, the plots, the checks, the grey test and the lock test, and came up with the idea of hiding and greying out bits.
