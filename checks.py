import math
import traceback
import torch
from data import make_bits, running_parity
from model import BitEmbedding, Attention, Synapse, NeuronModels, update_history, Synchrony, CTM, ctm_loss

# full sizes, used for every shape check
STRINGS = 5
WIDTH = 64
HEADS = 4
NEURONS = 128
MEMORY = 8          # remembered inputs per neuron
HIDDEN = 16         # hidden numbers per neuron, different from MEMORY so a mix-up can't hide
PICKS = 16          # picked neurons per side, which gives 16 * 17 / 2 = 136 pairs
TICKS = 7           # different from every other size, so a mix-up can't hide
STATE = 136         # size of the state that makes the query
LENGTHS = [4, 8, 16]

failed = []         # labels of the failed checks for the piece being checked


def report(label, ok, expected, got):
    print("  ok  " if ok else "  BAD ", label)
    if not ok:
        print("        expected:", expected)
        print("        got:     ", got)
        failed.append(label)


def check_shape(label, got, expected):
    report(f"{label} {expected}", tuple(got.shape) == expected, expected, tuple(got.shape))


def check_close(label, got, expected):
    ok = got.shape == expected.shape and torch.allclose(got, expected, atol=1e-3)
    report(label, ok, expected.tolist(), got.tolist())


def check_true(label, ok, expected):
    report(label, bool(ok), expected, "that was not the case")


def seeded_bits(length):
    g = torch.Generator()
    g.manual_seed(0)
    return make_bits(STRINGS, length, g)


def check_bit_embedding():
    embedder = BitEmbedding(WIDTH)
    for length in LENGTHS:
        bits = seeded_bits(length)
        before = embedder(bits)
        check_shape(f"shape with {length} bits", before, (STRINGS, length, WIDTH))

        # flip one bit: only the vector at that spot may change
        flipped = bits.clone()
        flipped[2, 1] = -flipped[2, 1]
        changed = (embedder(flipped) - before).abs().amax(dim=2) > 1e-4   # (strings, length), True where a vector moved
        only_spot = torch.zeros(STRINGS, length, dtype=torch.bool)
        only_spot[2, 1] = True
        check_true(f"flipping one of {length} bits changes only its own vector", torch.equal(changed, only_spot),
                   "a change at string 2, position 1 and nowhere else")

        # all bits equal: any difference between vectors must come from the position
        same = embedder(torch.ones(STRINGS, length))[0]                  # (length, width)
        gaps = torch.cdist(same, same) + 100 * torch.eye(length)         # ignore each vector's distance to itself
        check_true(f"all {length} positions get different vectors", gaps.min() > 1e-3,
                   "no two positions with the same vector")

    # by hand, width 4. Angles 0, 90, 180 give the points (0, 1), (-1, 0), (0, -1).
    # The position goes in slots 0 and 1, the bit (-1 or 1) in slot 2, and mix does nothing.
    # Sums: (0, 1, -1, 0), (-1, 0, 1, 0), (0, -1, 1, 0). Each has mean 0 and variance 2/4,
    # so LayerNorm divides by sqrt(0.5), which turns every 1 into 1.4142.
    tiny = BitEmbedding(4)
    with torch.no_grad():
        tiny.bit_embed.weight.copy_(torch.tensor([[0., 0., -1., 0.], [0., 0., 1., 0.]]))
        tiny.pos_embed.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]]))
        tiny.pos_embed.bias.zero_()
        tiny.mix.weight.copy_(torch.eye(4))
        tiny.mix.bias.zero_()
    r = 1.4142
    expected = torch.tensor([[[0., r, -r, 0.], [-r, 0., r, 0.], [0., -r, r, 0.]]])
    check_close("known numbers for bits -1, 1, 1", tiny(torch.tensor([[-1., 1., 1.]])), expected)


def check_attention():
    embedder = BitEmbedding(WIDTH)
    attention = Attention(query_size=STATE, width=WIDTH, heads=HEADS)
    state = torch.randn(STRINGS, STATE)
    for length in LENGTHS:
        bit_vectors = embedder(seeded_bits(length))
        output, weights = attention(state, bit_vectors)
        check_shape(f"output shape with {length} bits", output, (STRINGS, WIDTH))
        check_shape(f"weights shape with {length} bits", weights, (STRINGS, HEADS, length))
        check_close(f"weights add up to 1 for every head, {length} bits", weights.sum(dim=2), torch.ones(STRINGS, HEADS))
        check_true(f"no negative weights, {length} bits", (weights >= 0).all(), "every weight 0 or more")

        # attention has no sense of order: weights follow the bits, the output stays the same
        order = torch.randperm(length)
        new_output, new_weights = attention(state, bit_vectors[:, order])
        check_true(f"shuffling {length} bits shuffles the weights", torch.allclose(weights[:, :, order], new_weights, atol=1e-6),
                   "the same weights in the shuffled order")
        check_true(f"shuffling {length} bits keeps the output", torch.allclose(output, new_output, atol=1e-5),
                   "the same output")

        # a new state for string 2 must change what string 2 looks at, and no other string
        new_state = state.clone()
        new_state[2] = torch.randn(STATE)
        _, new_weights = attention(new_state, bit_vectors)
        changed = (new_weights - weights).abs().amax(dim=(1, 2)) > 1e-4  # (strings,)
        check_true(f"changing one state changes only that string's weights, {length} bits",
                   changed.tolist() == [False, False, True, False, False], "a change in string 2 only")

    # by hand, width 4, 2 heads, 2 positions, every layer set to "do nothing".
    # Head 0 of string 0: scores log(3) and 0, so the weights are 3/4 and 1/4.
    # All other queries are 0, so the scores tie and the weights are 1/2 and 1/2.
    # Position 0 holds (1, 0 | 0, 4) and position 1 holds (0, 8 | 8, 0), with | between the heads.
    tiny = Attention(query_size=4, width=4, heads=2)
    with torch.no_grad():
        for layer in [tiny.query, tiny.key, tiny.value, tiny.out]:
            layer.weight.copy_(torch.eye(4))
            layer.bias.zero_()
    q = math.log(3) * 2 ** 0.5                                           # times sqrt(2), because the code divides by sqrt(head_size)
    tiny_state = torch.tensor([[q, 0., 0., 0.], [0., 0., 0., 0.]])
    tiny_bits = torch.tensor([[1., 0., 0., 4.], [0., 8., 8., 0.]]).expand(2, 2, 4)
    output, weights = tiny(tiny_state, tiny_bits)
    check_close("known weights", weights, torch.tensor([[[0.75, 0.25], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]))
    check_close("known output", output, torch.tensor([[0.75, 2., 4., 2.], [0.5, 4., 4., 2.]]))


def check_synapse():
    synapse = Synapse(width=WIDTH, neurons=NEURONS)
    seen = torch.randn(STRINGS, WIDTH)
    neurons = torch.randn(STRINGS, NEURONS)
    out = synapse(seen, neurons)
    check_shape("output shape", out, (STRINGS, NEURONS))
    check_close("mean is 0 for every string", out.mean(dim=1), torch.zeros(STRINGS))
    check_close("spread is 1 for every string", out.std(dim=1, unbiased=False), torch.ones(STRINGS))

    # both inputs must matter, and strings must not leak into each other
    only_two = [False, False, True, False, False]
    new_seen = seen.clone()
    new_seen[2] = torch.randn(WIDTH)
    changed = (synapse(new_seen, neurons) - out).abs().amax(dim=1) > 1e-4
    check_true("changing what one string saw changes only that string", changed.tolist() == only_two, "a change in string 2 only")
    new_neurons = neurons.clone()
    new_neurons[2] = torch.randn(NEURONS)
    changed = (synapse(seen, new_neurons) - out).abs().amax(dim=1) > 1e-4
    check_true("changing one string's neurons changes only that string", changed.tolist() == only_two, "a change in string 2 only")

    # by hand, width 2, 4 neurons. Signal = neuron value, plus seen[0] for neuron 0.
    # Gates: 0 for neurons 0 to 2 (lets half through), -100 for neuron 3 (lets nothing through).
    # String 0: signals (2, -2, 0, 8) -> (1, -1, 0, 0). String 1: signals (-2, 0, 2, 5) -> (-1, 0, 1, 0).
    # Both have mean 0 and variance 2/4, so LayerNorm turns every 1 into 1.4142.
    tiny = Synapse(width=2, neurons=4)
    with torch.no_grad():
        tiny.layer1.weight.zero_()
        tiny.layer1.weight[0, 0] = 1.                                    # column 0 is seen[0]
        tiny.layer1.weight[:4, 2:] = torch.eye(4)                        # columns 2 to 5 are the neurons
        tiny.layer1.bias.zero_()
        tiny.layer1.bias[7] = -100.                                      # rows 4 to 7 are the gates
    tiny_out = tiny(torch.tensor([[1., 9.], [-2., 9.]]), torch.tensor([[1., -2., 0., 8.], [0., 0., 2., 5.]]))
    r = 1.4142
    check_close("known numbers", tiny_out, torch.tensor([[r, -r, 0., 0.], [-r, 0., r, 0.]]))


def check_neuron_models_shape():
    models = NeuronModels(neurons=NEURONS, memory=MEMORY, hidden=HIDDEN)
    out = models(torch.randn(STRINGS, NEURONS, MEMORY))
    check_shape("output shape", out, (STRINGS, NEURONS))


def check_neuron_models_behaviour():
    models = NeuronModels(neurons=NEURONS, memory=MEMORY, hidden=HIDDEN)
    history = torch.randn(STRINGS, NEURONS, MEMORY)
    out = models(history).reshape(STRINGS, NEURONS)

    # change one neuron's history: only that neuron's output may change
    new_history = history.clone()
    new_history[2, 10] += 1.
    changed = models(new_history).reshape(STRINGS, NEURONS) != out       # (strings, neurons)
    only_spot = torch.zeros(STRINGS, NEURONS, dtype=torch.bool)
    only_spot[2, 10] = True
    check_true("changing one neuron's history changes only that neuron", torch.equal(changed, only_spot),
               "a change at string 2, neuron 10 and nowhere else")

    # same history for every neuron: outputs still differ, because each neuron has its own weights
    same = models(torch.ones(STRINGS, NEURONS, MEMORY)).reshape(STRINGS, NEURONS)
    check_true("neurons with the same history give different outputs", same[0].unique().numel() > NEURONS // 2,
               "mostly different numbers across the neurons")


def check_neuron_models_known_numbers():
    # by hand, 2 neurons, 3 remembered inputs, 2 hidden numbers.
    # Layer 1: signal 0 = oldest input, signal 1 = newest input. Gates of 0 let half through.
    # Neuron 0 adds a bias of 1 to signal 0. Neuron 1 has a gate bias of -100, which blocks signal 1.
    # Layer 2: add the two hidden numbers, neuron 0 adds a bias of 1, and a gate of 0 lets half through.
    # String 0, neuron 0: (3+1)/2 + 4/2 = 4, then (4+1)/2 = 2.5.    Neuron 1: 6/2 + 0 = 3, then 3/2 = 1.5.
    # String 1, neuron 0: (1+1)/2 + 1/2 = 1.5, then (1.5+1)/2 = 1.25. Neuron 1: 2/2 + 0 = 1, then 1/2 = 0.5.
    tiny = NeuronModels(neurons=2, memory=3, hidden=2)
    check_shape("layer 2 weights shape (neurons, hidden, 2)", tiny.wei2, (2, 2, 2))
    with torch.no_grad():
        tiny.wei1.zero_()
        tiny.wei1[:, 0, 0] = 1.
        tiny.wei1[:, 2, 1] = 1.
        tiny.bias1.copy_(torch.tensor([[1., 0., 0., 0.], [0., 0., 0., -100.]]))
        tiny.wei2.copy_(torch.tensor([[1., 0.], [1., 0.]]).expand(2, 2, 2))
        tiny.bias2.copy_(torch.tensor([[1., 0.], [0., 0.]]))
    out = tiny(torch.tensor([[[3., 1., 4.], [6., 2., 8.]], [[1., 0., 1.], [2., 5., 5.]]]))
    check_close("known numbers", out.reshape(2, 2), torch.tensor([[2.5, 1.5], [1.25, 0.5]]))


def check_update_history():
    history = torch.randn(STRINGS, NEURONS, MEMORY)
    new_inputs = torch.randn(STRINGS, NEURONS)
    history[3, 50] = torch.tensor([3., 1., 4., 1., 5., 9., 2., 6.])      # the known list, hidden among random numbers
    new_inputs[3, 50] = 7.
    original = history.clone()
    out = update_history(history, new_inputs)
    check_shape("output shape", out, (STRINGS, NEURONS, MEMORY))
    check_close("3 1 4 1 5 9 2 6 with new input 7", out[3, 50], torch.tensor([1., 4., 1., 5., 9., 2., 6., 7.]))
    check_true("every neuron's newest slot is its new input", torch.equal(out[:, :, -1], new_inputs), "last slot = new input")
    check_true("every neuron's other slots move one step older", torch.equal(out[:, :, :-1], original[:, :, 1:]),
               "slots 1 to 7 moved to 0 to 6")
    check_true("the history passed in is left alone", torch.equal(history, original), "the same numbers as before the call")

    # change one neuron's history: only that neuron's output may change
    new_history = original.clone()
    new_history[2, 10] += 1.
    changed = (update_history(new_history, new_inputs) != out).any(dim=2)   # (strings, neurons)
    only_spot = torch.zeros(STRINGS, NEURONS, dtype=torch.bool)
    only_spot[2, 10] = True
    check_true("changing one neuron's history changes only that neuron", torch.equal(changed, only_spot),
               "a change at string 2, neuron 10 and nowhere else")


def check_synchrony_full_size():
    synchrony = Synchrony(neurons=NEURONS, picks=PICKS)
    z = torch.randn(STRINGS, NEURONS)
    old_sums = torch.randn(STRINGS, STATE)
    old_counts = torch.rand(STRINGS, STATE) * 5
    original = old_sums.clone()
    original_counts = old_counts.clone()
    sync, out, counts = synchrony(z, old_sums, old_counts)               # d starts at 0, so nothing is forgotten here
    check_shape("sync shape", sync, (STRINGS, STATE))
    check_shape("sums shape", out, (STRINGS, STATE))
    check_shape("counts shape", counts, (STRINGS, STATE))
    check_true("the old counts passed in are left alone", torch.equal(old_counts, original_counts), "the same numbers as before the call")
    check_true("without decay, every count goes up by 1", torch.allclose(counts, original_counts + 1), "old count + 1")
    check_true("sync is sums / sqrt(counts)", torch.allclose(sync, out / counts ** 0.5, atol=1e-5), "sums divided by the square root of the counts")
    check_true("the old sums passed in are left alone", torch.equal(old_sums, original), "the same numbers as before the call")

    # rebuild every pair with plain loops: row pick a times column pick b, for b from a upwards
    pairs = [(a, b) for a in range(PICKS) for b in range(a, PICKS)]
    products = torch.stack([z[:, synchrony.rows[a]] * z[:, synchrony.cols[b]] for a, b in pairs], dim=1)   # (strings, pairs)
    check_true("every pair is old sum + row neuron * column neuron", torch.allclose(out, original + products, atol=1e-5),
               "the same numbers as the plain loops")

    # two steps in a row must add up
    z2 = torch.randn(STRINGS, NEURONS)
    zeros = torch.zeros(STRINGS, STATE)
    _, first, first_counts = synchrony(z, zeros, zeros)
    _, second, _ = synchrony(z2, zeros, zeros)
    _, two_steps, _ = synchrony(z2, first, first_counts)
    check_true("two steps add up", torch.allclose(two_steps, first + second, atol=1e-5),
               "step 1 products + step 2 products")

    # change one picked neuron in string 2: only the pairs that use it may change, and only in string 2
    neuron = synchrony.rows[3].item()
    new_z = z.clone()
    new_z[2, neuron] += 1.
    changed = (synchrony(new_z, old_sums, old_counts)[1] - out).abs() > 1e-6            # (strings, pairs)
    expected = torch.zeros(STRINGS, STATE, dtype=torch.bool)
    expected[2] = torch.tensor([synchrony.rows[a].item() == neuron or synchrony.cols[b].item() == neuron for a, b in pairs])
    check_true("changing one neuron changes only the pairs that use it", torch.equal(changed, expected),
               "changes in string 2, only at pairs with that neuron")


def check_synchrony_picks():
    synchrony = Synchrony(neurons=NEURONS, picks=PICKS)
    both = torch.cat((synchrony.rows, synchrony.cols))
    check_true("picks are real neuron numbers", both.min() >= 0 and both.max() < NEURONS, "numbers from 0 to 127")

    # a second copy picks other neurons, until it loads the saved ones
    other = Synchrony(neurons=NEURONS, picks=PICKS)
    other.load_state_dict(synchrony.state_dict())
    z = torch.randn(STRINGS, NEURONS)
    zeros = torch.zeros(STRINGS, STATE)
    check_true("the picks are saved with the model", torch.equal(other(z, zeros, zeros)[1], synchrony(z, zeros, zeros)[1]),
               "the same output after loading the saved model")


def check_synchrony_known_numbers():
    # by hand, 4 neurons, 3 picks: rows read neurons 0, 1, 2 and columns read neurons 3, 1, 0.
    # String 0: rows (1, 2, 3), columns (4, 2, 1). Pairs in order: 1*4, 1*2, 1*1, 2*2, 2*1, 3*1 = 4, 2, 1, 4, 2, 3.
    # Added to the old sums 10, 20, 30, 40, 50, 60.
    # String 1: rows (2, -1, 0), columns (1, -1, 2). Pairs: 2*1, 2*-1, 2*2, -1*-1, -1*2, 0*2 = 2, -2, 4, 1, -2, 0.
    # Added to old sums of 0.
    tiny = Synchrony(neurons=4, picks=3)
    tiny.rows.copy_(torch.tensor([0, 1, 2]))
    tiny.cols.copy_(torch.tensor([3, 1, 0]))
    z = torch.tensor([[1., 2., 3., 4.], [2., -1., 0., 1.]])
    old_sums = torch.tensor([[10., 20., 30., 40., 50., 60.], [0., 0., 0., 0., 0., 0.]])
    _, sums, _ = tiny(z, old_sums, torch.zeros(2, 6))
    check_close("known sums without decay", sums, torch.tensor([[14., 22., 31., 44., 52., 63.], [2., -2., 4., 1., -2., 0.]]))


def check_synchrony_decay():
    # by hand, the same tiny example, but now with decay. log(2) keeps half, because exp(-log(2)) = 1/2.
    # Pair 0 has d = log(2). Pair 1 has d = -5, which must act like 0. The other pairs have d = 0.
    # String 0, old counts 3: pair 0 has sum 10/2 + 4 = 9 and count 3/2 + 1 = 2.5, so sync = 9 / sqrt(2.5) = 5.6921.
    # The other pairs have count 4, so sync is half the sum: 22, 31, 44, 52, 63 -> 11, 15.5, 22, 26, 31.5.
    # String 1, old sums and counts 0: the sums are the products, the counts are 1, so sync = sums.
    tiny = Synchrony(neurons=4, picks=3)
    tiny.rows.copy_(torch.tensor([0, 1, 2]))
    tiny.cols.copy_(torch.tensor([3, 1, 0]))
    with torch.no_grad():
        tiny.d.copy_(torch.tensor([[math.log(2), -5., 0., 0., 0., 0.]]))
    z = torch.tensor([[1., 2., 3., 4.], [2., -1., 0., 1.]])
    old_sums = torch.tensor([[10., 20., 30., 40., 50., 60.], [0., 0., 0., 0., 0., 0.]])
    old_counts = torch.tensor([[3., 3., 3., 3., 3., 3.], [0., 0., 0., 0., 0., 0.]])
    sync, sums, counts = tiny(z, old_sums, old_counts)
    products = [2., -2., 4., 1., -2., 0.]
    check_close("known sums with decay", sums, torch.tensor([[9., 22., 31., 44., 52., 63.], products]))
    check_close("known counts with decay", counts, torch.tensor([[2.5, 4., 4., 4., 4., 4.], [1., 1., 1., 1., 1., 1.]]))
    check_close("known sync with decay", sync, torch.tensor([[5.6921, 11., 15.5, 22., 26., 31.5], products]))


def check_synchrony_learning():
    synchrony = Synchrony(neurons=NEURONS, picks=PICKS)
    check_true("only the decay d is trained", [name for name, _ in synchrony.named_parameters()] == ["d"], "d and nothing else")
    sync, _, _ = synchrony(torch.randn(STRINGS, NEURONS), torch.randn(STRINGS, STATE), torch.ones(STRINGS, STATE))
    sync.sum().backward()
    check_true("training can move every decay from its start", (synchrony.d.grad != 0).all(), "a gradient for all 136 decays")

    # several steps in a row, then one backward pass, starting from decays that went below 0
    with torch.no_grad():
        synchrony.d.fill_(-0.5)
    synchrony.zero_grad()
    sums = torch.zeros(STRINGS, STATE)
    counts = torch.zeros(STRINGS, STATE)
    for step in range(5):
        sync, sums, counts = synchrony(torch.randn(STRINGS, NEURONS), sums, counts)
    sync.sum().backward()
    check_true("decays below 0 are put back to 0", (synchrony.d == 0).all(), "every decay at 0")
    check_true("decays can still learn after 5 steps", (synchrony.d.grad != 0).all(), "a gradient for all 136 decays")


def make_ctm(length, ticks=TICKS):
    return CTM(length=length, width=WIDTH, neurons=NEURONS, heads=HEADS, memory=MEMORY, hidden=HIDDEN, picks=PICKS, ticks=ticks)


def record(piece, calls):
    # after every call of this piece, store what went in and what came out
    piece.register_forward_hook(lambda _, inputs, output: calls.append((inputs, output)))


def check_ctm_full_size():
    for length in LENGTHS:
        model = make_ctm(length)
        bits = seeded_bits(length)
        answers, weights = model(bits)
        check_shape(f"answers shape with {length} bits", answers, (STRINGS, TICKS, length, 2))
        check_shape(f"weights shape with {length} bits", weights, (STRINGS, TICKS, HEADS, length))
        check_close(f"weights add up to 1 for every tick and head, {length} bits", weights.sum(dim=3), torch.ones(STRINGS, TICKS, HEADS))

        # nothing may be left over from the last call
        check_true(f"the same {length} bits give the same answers twice", torch.equal(model(bits)[0], answers), "the same answers")

        flipped = bits.clone()
        flipped[2, 1] = -flipped[2, 1]
        changed = (model(flipped)[0] - answers).abs().amax(dim=(1, 2, 3)) > 1e-6   # (strings,)
        check_true(f"flipping one of {length} bits changes only that string's answers",
                   changed.tolist() == [False, False, True, False, False], "a change in string 2 only")

        # the same model with 3 ticks must agree with the first 3 of 7 ticks
        short = make_ctm(length, ticks=3)
        short.load_state_dict(model.state_dict())
        check_true(f"extra ticks don't change the earlier answers, {length} bits", torch.allclose(short(bits)[0], answers[:, :3], atol=1e-5),
                   "the same first 3 ticks")


def check_ctm_wiring():
    # listen in on the pieces and check that each tick hands the right thing to the next piece
    model = make_ctm(16)
    looks, mixes, thoughts = [], [], []
    record(model.attention, looks)
    record(model.synapse, mixes)
    record(model.neuron_models, thoughts)
    model(seeded_bits(16))
    check_true("every piece runs once per tick", [len(looks), len(mixes), len(thoughts)] == [TICKS] * 3, "7 calls each")

    seen_ok = all(torch.equal(mixes[t][0][0], looks[t][1][0]) for t in range(TICKS))
    check_true("the synapse gets what attention saw this tick", seen_ok, "the same numbers in all 7 ticks")
    z_before = [model.start_z.expand(STRINGS, -1)] + [thoughts[t][1] for t in range(TICKS - 1)]
    z_ok = all(torch.equal(mixes[t][0][1], z_before[t]) for t in range(TICKS))
    check_true("the synapse gets last tick's neurons, first the start values", z_ok, "the same numbers in all 7 ticks")

    history = model.start_history.expand(STRINGS, -1, -1)
    history_ok = True
    for t in range(TICKS):
        given = thoughts[t][0][0]                                        # (strings, neurons, memory)
        history_ok = history_ok and torch.equal(given[:, :, :-1], history[:, :, 1:]) and torch.equal(given[:, :, -1], mixes[t][1])
        history = given
    check_true("the history moves one step per tick and ends with the synapse output", history_ok, "true in all 7 ticks")


def check_ctm_known_numbers():
    # by hand, 4 neurons, 3 picks (6 pairs), 3 bits, 3 ticks, no decay.
    # Start z is s = (1, 2, 0, -1). The neuron models are set so that z is always v = (2, 1, 1, 0) afterwards.
    # Answer pairs use neurons 0, 1, 3. Products of s: 1, 2, -1, 4, -2, 1. Products of v: 4, 2, 0, 1, 0, 0.
    # The start counts too, so after tick t the answer sync is (s products + t * v products) / sqrt(t + 1).
    # Query pairs use neurons 1, 2, 3. Products of s: 4, 0, -2, 0, 0, 1. Products of v: 1, 1, 0, 1, 0, 0.
    # The query is made before z changes, so in tick t it is (s products + (t - 1) * v products) / sqrt(t).
    # The answer layer does nothing, so the 6 sync numbers become 3 positions with 2 scores each.
    model = CTM(length=3, width=8, neurons=4, heads=2, memory=3, hidden=2, picks=3, ticks=3)
    with torch.no_grad():
        model.start_z.copy_(torch.tensor([1., 2., 0., -1.]))
        for p in [model.neuron_models.wei1, model.neuron_models.bias1, model.neuron_models.wei2]:
            p.zero_()
        model.neuron_models.bias2.copy_(torch.tensor([[4., 0.], [2., 0.], [2., 0.], [0., 0.]]))   # a gate of 0 lets half through
        model.answer.weight.copy_(torch.eye(6))
        model.answer.bias.zero_()
    for picked in [model.ans_sync.rows, model.ans_sync.cols]:
        picked.copy_(torch.tensor([0, 1, 3]))
    for picked in [model.query_sync.rows, model.query_sync.cols]:
        picked.copy_(torch.tensor([1, 2, 3]))
    looks = []
    record(model.attention, looks)
    answers, _ = model(torch.tensor([[-1., 1., 1.], [1., 1., -1.]]))
    expected = torch.stack([torch.tensor([[5., 4.], [-1., 5.], [-2., 1.]]) / 2 ** 0.5,
                            torch.tensor([[9., 6.], [-1., 6.], [-2., 1.]]) / 3 ** 0.5,
                            torch.tensor([[13., 8.], [-1., 7.], [-2., 1.]]) / 2])
    check_close("known answers for 3 ticks", answers, expected.expand(2, 3, 3, 2))
    queries = torch.stack([inputs[0] for inputs, _ in looks], dim=1)     # (strings, ticks, pairs)
    expected = torch.stack([torch.tensor([4., 0., -2., 0., 0., 1.]),
                            torch.tensor([5., 1., -2., 1., 0., 1.]) / 2 ** 0.5,
                            torch.tensor([6., 2., -2., 2., 0., 1.]) / 3 ** 0.5])
    check_close("known queries for 3 ticks", queries, expected.expand(2, 3, 6))


def check_ctm_learning():
    model = make_ctm(8)
    bits = seeded_bits(8)
    answers, _ = model(bits)
    (answers * torch.randn(answers.shape)).sum().backward()
    stuck = [name for name, p in model.named_parameters() if p.grad is None or (p.grad == 0).all()]
    report("every trained part gets a gradient", stuck == [], "no stuck parts", stuck)
    check_true("the start history learns in slots 1 to 7", (model.start_history.grad[:, 1:] != 0).any(dim=0).all(), "a gradient in each of those slots")

    # practise on 5 strings: the error for running parity must drop a lot
    targets = running_parity(bits)                                       # (strings, length), values 0 and 1
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []
    for step in range(100):
        answers, _ = model(bits)
        loss = torch.nn.functional.cross_entropy(answers[:, -1].reshape(-1, 2), targets.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    report("100 training steps on 5 strings at least halve the error", losses[-1] < losses[0] / 2,
           f"below {losses[0] / 2:.3f}", f"{losses[-1]:.3f}")


def make_blinding_ctm(length):
    # small and untrained, with 20 ticks so there are 10 early and 10 late ones
    return CTM(length=length, width=16, neurons=32, heads=HEADS, memory=MEMORY, hidden=4, picks=PICKS, ticks=20)


def check_blinding_defaults():
    model = make_blinding_ctm(16)
    bits = seeded_bits(16)
    with torch.no_grad():
        answers, weights = model(bits)
        same_answers, same_weights = model(bits, hide=[14, 15], blind_ticks=())
    # nan is never equal to anything, so this also fails if either run is broken
    check_true("1. defaults give the same answers as hiding on no ticks", torch.equal(answers, same_answers), "exactly the same answers")
    check_true("1. defaults give the same weights as hiding on no ticks", torch.equal(weights, same_weights), "exactly the same weights")
    check_true("5. no nan or inf with the defaults", answers.isfinite().all() and weights.isfinite().all(), "only normal numbers")


def check_blinding_early_ticks():
    model = make_blinding_ctm(16)
    with torch.no_grad():
        answers, weights = model(seeded_bits(16), hide=[14, 15], blind_ticks=range(0, 10))   # weights: (strings, ticks, heads, length)
    check_shape("weights shape while blinding", weights, (STRINGS, 20, HEADS, 16))
    check_true("2. bits 14 and 15 get exactly 0 on ticks 0 to 9", (weights[:, :10, :, 14:] == 0).all(), "0 for every string and head")
    check_true("3. bits 14 and 15 get more than 0 on ticks 10 to 19", (weights[:, 10:, :, 14:] > 0).all(), "above 0 for every string and head")
    check_close("4. every head's weights still add up to 1 while blind", weights[:, :10].sum(dim=3), torch.ones(STRINGS, 10, HEADS))
    check_true("5. no nan or inf while blinding", answers.isfinite().all() and weights.isfinite().all(), "only normal numbers")


def check_blinding_late_ticks():
    model = make_blinding_ctm(16)
    bits = seeded_bits(16)
    with torch.no_grad():
        answers, weights = model(bits)
        late_answers, late_weights = model(bits, hide=[14, 15], blind_ticks=range(10, 20))
    check_true("6. blinding ticks 10 to 19 leaves the answers on ticks 0 to 9 alone", torch.equal(answers[:, :10], late_answers[:, :10]), "exactly the same answers")
    check_true("6. blinding ticks 10 to 19 leaves the weights on ticks 0 to 9 alone", torch.equal(weights[:, :10], late_weights[:, :10]), "exactly the same weights")


def check_blinding_other_sizes():
    for length, hide in [(16, [0]), (4, [0]), (4, [2, 3])]:
        model = make_blinding_ctm(length)
        with torch.no_grad():
            answers, weights = model(seeded_bits(length), hide=hide, blind_ticks=range(0, 10))
        seen = [bit for bit in range(length) if bit not in hide]
        label = f"7. {length} bits, hide={hide}:"
        check_true(f"{label} hidden bits get 0 while blind", (weights[:, :10][:, :, :, hide] == 0).all(), "0 for every string and head")
        check_true(f"{label} the other bits get more than 0 while blind", (weights[:, :10][:, :, :, seen] > 0).all(), "above 0 for every string and head")
        check_true(f"{label} every bit gets more than 0 afterwards", (weights[:, 10:] > 0).all(), "above 0 for every string and head")
        check_true(f"{label} no nan or inf", answers.isfinite().all() and weights.isfinite().all(), "only normal numbers")


def check_blinding_training():
    model = make_blinding_ctm(16)
    bits = seeded_bits(16)
    answers, _ = model(bits)
    loss = ctm_loss(answers, running_parity(bits))
    loss.backward()
    # backward doesn't crash on nan, so look at the numbers too
    check_true("8. the training loss is a normal number with the defaults", loss.isfinite(), "not nan or inf")
    bad = [name for name, p in model.named_parameters() if p.grad is None or not p.grad.isfinite().all()]
    report("8. every trained part gets a normal gradient", bad == [], "no parts with a missing, nan or inf gradient", bad)


def scores_for(right, targets):
    # turn "probability of the right answer" (strings, ticks, length) into scores (strings, ticks, length, 2)
    p = torch.tensor(right)
    t = torch.tensor(targets).unsqueeze(1).expand(p.shape)
    p_one = torch.where(t == 1, p, 1 - p)                                # probability of answering 1
    return torch.stack((1 - p_one, p_one), dim=-1).log().requires_grad_()


def check_ctm_loss_full_size():
    for length in LENGTHS:
        bits = seeded_bits(length)
        targets = running_parity(bits)
        model = make_ctm(length)
        answers, _ = model(bits)
        loss = ctm_loss(answers, targets)
        check_shape(f"one single number with {length} bits", loss, ())
        loss.backward()
        check_true(f"the model gets a gradient from it, {length} bits", (model.answer.weight.grad != 0).any(), "a gradient in the answer layer")


def check_ctm_loss_simple_cases():
    targets = running_parity(seeded_bits(16))
    # equal scores mean 50/50 everywhere, so the error is -log(0.5) = 0.6931
    check_close("pure guessing gives 0.6931", ctm_loss(torch.zeros(STRINGS, TICKS, 16, 2), targets), torch.tensor(0.6931))
    perfect = 20. * torch.nn.functional.one_hot(targets, 2).float().unsqueeze(1).expand(-1, TICKS, -1, -1)
    check_close("perfect answers give 0", ctm_loss(perfect, targets), torch.tensor(0.))


def check_ctm_loss_known_numbers():
    # by hand, 2 strings, 3 ticks, 2 positions. The numbers are the probability given to the right answer.
    # The error is -log(p): 0.5 -> 0.6931, 0.8 -> 0.2231, 0.1 -> 2.3026, 0.9 -> 0.1054.
    # Entropy is lowest when p is far from 0.5, right or wrong.
    # String 0: smallest error in tick 1 (0.2231), most sure in tick 2 (sure but wrong, 2.3026). Average 1.2629.
    # String 1: tick 0 has the smallest error and is the most sure (0.1054). Average 0.1054.
    # Loss: (1.2629 + 0.1054) / 2 = 0.6841.
    targets = [[0, 1], [1, 1]]
    answers = scores_for([[[0.5, 0.5], [0.8, 0.8], [0.1, 0.1]], [[0.9, 0.9], [0.5, 0.5], [0.6, 0.6]]], targets)
    loss = ctm_loss(answers, torch.tensor(targets))
    check_close("known number", loss, torch.tensor(0.6841))
    loss.backward()
    used = (answers.grad != 0).any(dim=3).any(dim=2)                     # (strings, ticks)
    report("only the picked ticks are trained", used.tolist() == [[False, True, True], [True, False, False]],
           [[False, True, True], [True, False, False]], used.tolist())


def check_ctm_loss_surest_tick():
    # by hand, the entropy must be averaged over the positions, so one very sure position can't hide an unsure one.
    # Tick 0: one position certain, one 50/50. Entropy (0 + 0.6931) / 2 = 0.3466, error (0 + 0.6931) / 2 = 0.3466.
    # Tick 1: both positions 0.1. Entropy 0.3251 each, so this is the surest tick. Error 2.3026.
    # Smallest error 0.3466, surest tick's error 2.3026. Average 1.3246.
    targets = [[0, 1], [1, 0]]
    right = [[1 - 1e-6, 0.5], [0.1, 0.1]]
    answers = scores_for([right, right], targets)
    check_close("one very sure position doesn't make the whole tick sure", ctm_loss(answers, torch.tensor(targets)), torch.tensor(1.3246))


if __name__ == "__main__":
    pieces = [
        ("BitEmbedding", [check_bit_embedding]),
        ("Attention", [check_attention]),
        ("Synapse", [check_synapse]),
        ("NeuronModels", [check_neuron_models_shape, check_neuron_models_behaviour, check_neuron_models_known_numbers]),
        ("update_history", [check_update_history]),
        ("Synchrony", [check_synchrony_full_size, check_synchrony_picks, check_synchrony_known_numbers,
                       check_synchrony_decay, check_synchrony_learning]),
        ("CTM", [check_ctm_full_size, check_ctm_wiring, check_ctm_known_numbers, check_ctm_learning]),
        ("Blinding", [check_blinding_defaults, check_blinding_early_ticks, check_blinding_late_ticks,
                      check_blinding_other_sizes, check_blinding_training]),
        ("ctm_loss", [check_ctm_loss_full_size, check_ctm_loss_simple_cases, check_ctm_loss_known_numbers, check_ctm_loss_surest_tick]),
    ]
    summary = []
    for name, checks in pieces:
        print(name)
        failed.clear()
        for check in checks:
            torch.manual_seed(0)                                         # every check starts from the same seed
            try:
                check()
            except Exception:                                            # a crash is a FAIL, but the other checks still run
                print("  BAD ", check.__name__, "crashed")
                print(traceback.format_exc())
                failed.append("crashed")
        summary.append(f"{'FAIL' if failed else 'PASS'}  {name}")
        print()
    print("\n".join(summary))
