# ctm-parity

Why do some Continuous Thought Machines learn to read backwards?

A [Continuous Thought Machine](https://arxiv.org/abs/2505.05522) (CTM, Sakana AI) can look at its whole input for many steps and choose where to look at each one. In the paper's parity task, one run learned to read the bits left to right and another right to left, and both solved it.

Backwards is strange, because every answer depends on the first bit, which that run looks at last. This project rebuilds a small CTM from scratch and tries to work out what each kind is doing.

## The task

Given 16 bits of +1 and -1, say at every position whether the number of -1s so far is even (0) or odd (1).

## Status

- [x] Parity data and tests
- [x] Warm-up: an RNN that gets all 65,536 strings right, and a memory swap showing its answers depend on the parity it stores
- [ ] The CTM: embedding, attention, synapse and neuron-level models done; synchronization, tick loop and loss to go
- [ ] Train many copies and sort them into forwards and backwards
- [ ] Work out how each kind solves it

## Run it

```
pip install -r requirements.txt
python test_data.py
python train_rnn.py
python evaluate.py
python checks.py
```

I write the model and the experiments. Claude explains, reviews, and writes the checks and most of the comments.