import torch
import torch.nn as nn
from data import make_bits
import torch.nn.functional as F


class BitEmbedding(nn.Module):
    """Takes in strings of -1/1 bits and gives out one vector of `width` numbers per bit.
    Its job is to put both the bit's value and its position in the string into that vector."""

    def __init__(self, width):
        super().__init__()
        self.bit_embed = nn.Embedding(2, width)    # table: (2, width), one row per bit value
        self.pos_embed = nn.Linear(2, width)       # (positions, 2) -> (positions, width)
        self.mix = nn.Linear(width, width)         # (..., width) -> (..., width)
        self.norm = nn.LayerNorm(width)            # (..., width) -> (..., width)

    def forward(self, bits):                                             # bits: (strings, positions), values -1. and 1.
        positions = bits.shape[1]                                        # a plain int, e.g. 16

        # 1. an embedding looks up rows by integer index, so -1/1 must become 0/1
        rows = (bits + 1) / 2                                            # (strings, positions), values 0. and 1.
        rows = rows.to(torch.int64)                                      # (strings, positions), values 0 and 1
        bit_vectors = self.bit_embed(rows)                               # (strings, positions, width)

        # 2. one angle per position, so that each position gets its own number
        degrees = torch.linspace(0, 180, positions, device=bits.device)  # (positions,)
        angles = torch.deg2rad(degrees)                                  # (positions,), because sin/cos expect radians

        # 3. each angle becomes a point on the half circle, so neighbours stay close together
        minus_sin = -torch.sin(angles)                                   # (positions,)
        cos = torch.cos(angles)                                          # (positions,)
        points = torch.stack([minus_sin, cos], dim=-1)                   # (positions, 2)

        # 4. add position to value; every string gets the same position vectors (broadcasting)
        pos_vectors = self.pos_embed(points)                             # (positions, width)
        summed = bit_vectors + pos_vectors                               # (strings, positions, width)

        # 5. mix the features, then normalise each vector to keep its numbers at a steady scale
        mixed = self.mix(summed)                                         # (strings, positions, width)
        out = self.norm(mixed)                                           # (strings, positions, width)
        return out                                                       # (strings, positions, width)


class Attention(nn.Module):
    """Takes in a state and the bit vectors, and gives out one summary vector per string plus the attention weights.
    Its job is to let the state choose which bits to look at."""

    def __init__(self, query_size, width, heads):
        super().__init__()
        self.width = width                         # a plain int, e.g. 64
        self.heads = heads                         # a plain int, e.g. 4
        self.head_size = width // heads            # a plain int, e.g. 64 // 4 = 16 numbers per head
        self.query = nn.Linear(query_size, width)  # (strings, query_size) -> (strings, width)
        self.key = nn.Linear(width, width)         # (strings, positions, width) -> same shape
        self.value = nn.Linear(width, width)       # (strings, positions, width) -> same shape
        self.out = nn.Linear(width, width)         # (strings, width) -> (strings, width)

    def forward(self, state, bits_vectors,hide=None):                    # state: (strings, query_size), bits_vectors: (strings, positions, width), hide: a list of positions like [14, 15], or None
        # 1. query = what the state is looking for, key = what each bit offers, value = what each bit passes on
        query = self.query(state)                                        # (strings, width), one query per string
        key = self.key(bits_vectors)                                     # (strings, positions, width)
        values = self.value(bits_vectors)                                # (strings, positions, width)
        batch = bits_vectors.shape[0]                                    # a plain int, the number of strings, e.g. 5
        self.num_bits = bits_vectors.shape[1]                            # a plain int, the number of positions, e.g. 16

        # 2. split width into heads, then swap so heads comes before positions:
        #    @ multiplies the last two dimensions, so each head is handled separately
        query = query.reshape(batch, 1, self.heads, self.head_size).transpose(1, 2)                # (strings, heads, 1, head_size)
        key = key.reshape(batch, self.num_bits, self.heads, self.head_size).transpose(1, 2)        # (strings, heads, positions, head_size)
        values = values.reshape(batch, self.num_bits, self.heads, self.head_size).transpose(1, 2)  # (strings, heads, positions, head_size)

        # 3. dot product of the query with every key: a bigger score means a better match
        scores = query @ key.transpose(-2, -1)                           # (.., 1, head_size) @ (.., head_size, positions) -> (strings, heads, 1, positions)
        scores = scores / (self.head_size ** 0.5)                        # same shape, scaled down so softmax doesn't put nearly everything on one bit

        # hide some bits if asked: a score of minus infinity becomes a weight of exactly 0 in the softmax
        if hide is not None:                                             # without this, None would select every score
            scores[:,:,:,hide] = float("-inf")                           # same shape, only the hidden positions change

        # 4. turn scores into weights that add up to 1 across the positions
        weights = torch.softmax(scores, dim=-1)                          # (strings, heads, 1, positions)

        # 5. weighted average of the values, then join the heads back together
        output = weights @ values                                        # (.., 1, positions) @ (.., positions, head_size) -> (strings, heads, 1, head_size)
        output = output.reshape(batch, self.heads * self.head_size)      # (strings, width), heads laid side by side
        output = self.out(output)                                        # (strings, width), lets the heads mix
        weights = weights.squeeze(2)                                     # (strings, heads, positions), drops the size-1 query dimension
        return output, weights                                           # (strings, width) and (strings, heads, positions)


class Synapse(nn.Module):
    """Takes in what attention saw and the current neuron values, and gives out one new number per neuron.
    Its job is to combine the two, so each neuron's input depends on both."""

    def __init__(self, width, neurons):
        super().__init__()
        self.layer1 = nn.Linear(width + neurons, 2 * neurons)  # (strings, width + neurons) -> (strings, 2 * neurons), signals and gates
        self.glu = nn.GLU()                                    # (strings, 2 * neurons) -> (strings, neurons)
        self.layer_norm = nn.LayerNorm(neurons)                # (strings, neurons) -> (strings, neurons)

    def forward(self, seen, neuron_values):                              # seen: (strings, width), neuron_values: (strings, neurons)
        # 1. lay the two inputs side by side, so one layer can use both
        matrix = torch.cat((seen, neuron_values), dim=1)                 # (strings, width + neurons)

        # 2. make two numbers per neuron: a signal and a gate, because the GLU needs both
        matrix = self.layer1(matrix)                                     # (strings, 2 * neurons)

        # 3. signal * sigmoid(gate): the gate becomes 0 to 1 and decides how much signal gets through
        matrix = self.glu(matrix)                                        # (strings, neurons), first half = signals, second half = gates

        # 4. normalise each string's neurons to keep the numbers at a steady scale
        matrix = self.layer_norm(matrix)                                 # (strings, neurons)
        return matrix                                                    # (strings, neurons)

class NeuronModels(nn.Module):
    """Takes in each neuron's remembered inputs and gives out one new value per neuron.
    Its job is to give every neuron its own small private network, so each one reacts to its history in its own way."""

    def __init__(self,neurons,memory,hidden):
        super().__init__()
        self.b1 = 1/((memory+2*hidden)**0.5)                                 # a plain number, the largest starting weight in layer 1: 1 / sqrt(inputs + outputs)
        self.b2 = 1/((hidden+2)**0.5)                                        # a plain number, the same rule for layer 2: hidden inputs, 2 outputs
        self.wei1 = nn.Parameter(torch.empty((neurons,memory,2*hidden)).uniform_(-self.b1, self.b1)) # (neurons, memory, 2 * hidden), one weight table per neuron
        self.bias1 = nn.Parameter(torch.zeros((neurons,2*hidden)))           # (neurons, 2 * hidden)
        self.wei2 = nn.Parameter(torch.empty((neurons,hidden,2)).uniform_(-self.b2, self.b2)) # (neurons, hidden, 2), a signal and a gate per neuron
        self.bias2 = nn.Parameter(torch.zeros((neurons,2)))                  # (neurons, 2)
        self.glu = nn.GLU()                                                  # halves the last dimension: signal * sigmoid(gate)

    def forward(self,history):                                               # history: (strings, neurons, memory)
        # 1. layer 1: s = string, n = neuron, i = input, o = output. n is in both inputs and the result,
        #    so each neuron uses only its own weights, and i is summed away
        matrix = torch.einsum("sni,nio->sno",history,self.wei1)+self.bias1   # (strings, neurons, 2 * hidden)

        # 2. the gates decide how much of each hidden signal gets through
        matrix= self.glu(matrix)                                             # (strings, neurons, hidden)

        # 3. layer 2: turn the hidden numbers into one signal and one gate per neuron
        matrix = torch.einsum("sni,nio->sno",matrix,self.wei2)+self.bias2    # (strings, neurons, 2)

        # 4. the last gate leaves a single number per neuron
        matrix= self.glu(matrix)                                             # (strings, neurons, 1)

        # 5. drop the size-1 dimension, because the answer is one plain number per neuron
        matrix = matrix.squeeze(-1)                                          # (strings, neurons)

        return matrix                                                        # (strings, neurons)

def update_history(history, new_inputs):                                     # history: (strings, neurons, memory), new_inputs: (strings, neurons)
    """Takes in each neuron's remembered inputs and one new input per neuron, and gives out the updated memory.
    Its job is to forget the oldest input and remember the newest, so the memory stays the same length."""

    # 1. drop the oldest input, which sits in slot 0
    history = history[:,:,1:]                                                # (strings, neurons, memory - 1)

    # 2. give the new inputs a memory dimension, because cat needs the same number of dimensions
    new_inputs = new_inputs.unsqueeze(2)                                     # (strings, neurons, 1)

    # 3. put the newest input at the end
    out = torch.cat((history,new_inputs),dim=2)                              # (strings, neurons, memory)
    return out                                                               # (strings, neurons, memory)

class Synchrony(nn.Module):
    """Takes in the current neuron values plus the running sums and counts so far, and gives out the synchrony, the new sums and the new counts.
    Its job is to measure how much each pair of picked neurons is active together, with a learned decay that decides how fast each pair forgets."""

    def __init__(self, neurons, picks):
        super().__init__()
        # 1. pick the neurons once, here, so every call compares the same pairs
        neuron_row = torch.randint(0,neurons,(picks,))                       # (picks,), random neuron numbers for the rows
        neuron_col = torch.randint(0,neurons,(picks,))                       # (picks,), random neuron numbers for the columns

        # 2. the spots on and above the diagonal of a (picks, picks) table: i = row, j = column
        i, j = torch.triu_indices(picks, picks)                              # (pairs,) each, pairs = picks * (picks + 1) / 2, e.g. 16 * 17 / 2 = 136

        # 3. one learned decay per pair. 0 means forget nothing, a bigger number means forget faster
        self.num_pairs = len(i)                                              # a plain int, e.g. 136
        self.d = nn.Parameter(torch.zeros(1,self.num_pairs))                 # (1, pairs), the 1 lets every string share the same decays


        # 4. a buffer is saved with the model but not trained, which fits because these are fixed positions
        self.register_buffer("rows",neuron_row)                              # (picks,)
        self.register_buffer("cols",neuron_col)                              # (picks,)
        self.register_buffer("i",i)                                          # (pairs,)
        self.register_buffer("j",j)                                          # (pairs,)

    def forward(self,z_neurons,old_sums,old_counts):                         # z_neurons: (strings, neurons), old_sums and old_counts: (strings, pairs)
        # 1. read the values of the picked neurons
        z_row = z_neurons[:,self.rows]                                       # (strings, picks)
        z_col = z_neurons[:,self.cols]                                       # (strings, picks)

        
        # 2. turn the decay into the share of the past to keep: exp(-0) = 1 keeps all, exp(-15) keeps almost nothing.
        #    the limits are applied outside the gradient (no_grad), so they can't block d from learning
        with torch.no_grad():
            self.d.clamp_(0, 15)                                             # (1, pairs), values 0 to 15, the _ means it changes d itself
        keep = torch.exp(-self.d)                                            # (1, pairs), values from almost 0 up to 1

        # 3. multiply every row value by every column value: s = string, r = row, c = column. Nothing is summed away
        multi_tensor = torch.einsum("sr,sc->src",z_row,z_col)                # (strings, picks, picks)

        # 4. keep only the spots on and above the diagonal, laid out in one line
        products = multi_tensor[:,self.i,self.j]                             # (strings, pairs)

        # 5. shrink the past by keep, then add this step: products go to the sums, and 1 goes to the counts
        sums_out = keep*old_sums+products                                    # (strings, pairs)
        counts = keep * old_counts +1                                        # (strings, pairs), how many steps are remembered

        # 6. divide by the square root of the count, so the numbers don't grow just because more steps went by
        sync = sums_out/torch.sqrt(counts)                                   # (strings, pairs)

        return sync, sums_out, counts                                        # (strings, pairs) for all three

class CTM(nn.Module):
    """Takes in strings of -1/1 bits and gives out, for every tick, two scores per bit position plus the attention weights.
    Its job is to join all the pieces into one loop, so the model can look at the bits several times and update its answer each tick."""

    def __init__(self,length, width, neurons, heads, memory, hidden, picks, ticks):
        super().__init__()
        # 1. the pieces of the loop
        self.pairs = picks*(picks+1)//2                                       # a plain int, e.g. 16 * 17 / 2 = 136
        self.bit_embed = BitEmbedding(width=width)                            # (strings, length) -> (strings, length, width)
        self.attention =Attention(query_size=self.pairs,width=width,heads=heads) # (strings, pairs) and the bit vectors -> (strings, width)
        self.synapse = Synapse(width=width,neurons=neurons)                   # (strings, width) and (strings, neurons) -> (strings, neurons)
        self.neuron_models = NeuronModels(neurons=neurons,memory=memory,hidden=hidden) # (strings, neurons, memory) -> (strings, neurons)
        self.query_sync = Synchrony(neurons=neurons,picks=picks)              # (strings, neurons) -> (strings, pairs), decides where to look
        self.ans_sync = Synchrony(neurons=neurons,picks=picks)                # (strings, neurons) -> (strings, pairs), decides the answer

        # 2. two scores per bit position, one for each possible answer (0 or 1)
        self.answer = nn.Linear(self.pairs, length*2)                         # (strings, pairs) -> (strings, length * 2)

        self.length = length                                                  # a plain int, e.g. 16
        self.ticks = ticks                                                    # a plain int, how many times the loop runs

        # 3. learned starting values, because the first tick has no earlier tick to read from
        b_z = 1/(neurons**0.5)                                                # a plain number, the largest starting value for z
        b_h = 1/((neurons+memory)**0.5)                                       # a plain number, the largest starting value for the history
        self.start_z = nn.Parameter(torch.empty(neurons).uniform_(-b_z, b_z)) # (neurons,)
        self.start_history = nn.Parameter(torch.empty(neurons, memory).uniform_(-b_h, b_h)) # (neurons, memory)
   

    def forward(self, bits,hide = None,blind_ticks = ()):                     # bits: (strings, length), hide: a list of positions or None, blind_ticks: the ticks that hide them, counted from 0
        strings = bits.shape[0]                                               # a plain int, e.g. 5
        bit_vectors = self.bit_embed(bits)                                    # (strings, length, width), never changes, so made once

        # starting values: every string starts the same
        z = self.start_z.expand(strings, -1)                                  # (strings, neurons)
        history = self.start_history.expand(strings, -1, -1)                  # (strings, neurons, memory)

        query_sums = torch.zeros(strings, self.pairs, device=bits.device)     # (strings, pairs)
        query_counts = torch.zeros(strings, self.pairs, device=bits.device)   # (strings, pairs)
        ans_sums = torch.zeros(strings, self.pairs, device=bits.device)       # (strings, pairs)
        ans_counts = torch.zeros(strings, self.pairs, device=bits.device)     # (strings, pairs)

        # the answer sums also count the starting z
        _, ans_sums, ans_counts = self.ans_sync(z, ans_sums, ans_counts)      # both (strings, pairs), _ ignores the synchrony

        all_answers = []
        all_weights = []

        for tick in range(self.ticks):
            # 1. how pairs have moved together so far decides where to look
            query, query_sums, query_counts = self.query_sync(z, query_sums, query_counts) # all (strings, pairs)

            # 2. look at the bits, without the hidden ones on blind ticks
            if tick in blind_ticks:
                seen, weights = self.attention(query, bit_vectors,hide)       # (strings, width), (strings, heads, length), weight 0 on hidden bits
            else:
                seen, weights = self.attention(query, bit_vectors)            # same shapes, every bit visible

            # 3. mix what it saw with what every neuron said last tick
            new_inputs = self.synapse(seen, z)                                # (strings, neurons)

            # 4. add them to each neuron's list
            history = update_history(history, new_inputs)                     # (strings, neurons, memory)

            # 5. every neuron turns its list into its new output
            z = self.neuron_models(history)                                   # (strings, neurons)

            # 6. update the pairs used for the answer
            ans, ans_sums, ans_counts = self.ans_sync(z, ans_sums, ans_counts) # all (strings, pairs)

            # 7. read this tick's answers
            scores = self.answer(ans)                                         # (strings, length * 2)
            scores = scores.reshape(strings, self.length, 2)                  # (strings, length, 2)

            # 8. keep them
            all_answers.append(scores)                                        # a list with one (strings, length, 2) per tick
            all_weights.append(weights)                                       # a list with one (strings, heads, length) per tick

        all_answers = torch.stack(all_answers, dim=1)                         # (strings, ticks, length, 2)
        all_weights = torch.stack(all_weights, dim=1)                         # (strings, ticks, heads, length)
        return all_answers, all_weights                                       # (strings, ticks, length, 2) and (strings, ticks, heads, length)

def ctm_loss(answers, targets):                                               # answers: (strings, ticks, length, 2), targets: (strings, length), values 0 and 1
    """Takes in the scores of every tick and the right answers, and gives out one number: how wrong the model is.
    Its job is to train two ticks per string: the one with the smallest error, and the one where the model is most sure."""

    strings, ticks, length, _ = answers.shape                                 # plain ints, e.g. 5, 7, 16

    # 1. the error of every tick: compare each one with the same right answers
    copied = targets.unsqueeze(1).expand(-1, ticks, -1)                       # (strings, ticks, length)
    loss = F.cross_entropy(answers.reshape(-1, 2), copied.reshape(-1), reduction="none") # (strings * ticks * length,), one error per answer
    loss = (loss.reshape(strings, ticks, length)).mean(dim=2)                 # (strings, ticks), averaged over the positions

    # 2. the entropy of every tick: -sum(p * log(p)) over the 2 choices, averaged over the positions. Low means sure
    log = F.log_softmax(answers, dim=-1)                                      # (strings, ticks, length, 2), the log of each probability
    entropy = -(log.exp() * log).sum(dim=-1).mean(dim=2)                      # (strings, ticks)

    # 3. pick two ticks for every string
    min_loss_tick = loss.argmin(dim=1)                                        # (strings,), the tick number with the smallest error
    min_entropy_tick = entropy.argmin(dim=1)                                  # (strings,), the tick number where it is most sure

    # 4. read the error at those ticks
    rows = torch.arange(strings, device=answers.device)                       # (strings,), the numbers 0, 1, 2, ... to pair each string with its own tick
    least_loss = loss[rows, min_loss_tick]                                    # (strings,)
    surest_loss = loss[rows, min_entropy_tick]                                # (strings,)

    # 5. average the two errors, then average over the strings
    avg_loss = ((least_loss +surest_loss)/2).mean(dim=0)                      # (), a single number

    return avg_loss                                                           # (), a single number