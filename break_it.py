import torch
from data import running_parity
from rnn import RNN
from evaluate import all_strings
torch.set_printoptions(precision=2, sci_mode=False)
rnn = RNN(hidden_size=32)
rnn.load_state_dict(torch.load("checkpoints/rnn/rnn_seed0.pt"))
bits = all_strings(16)
ans = running_parity(bits)

def finish(memory,bits):
    scores = []
    for i in range(8,16):
        bits_mem = bits[:,i:i+1]
        mem = torch.cat((bits_mem,memory),dim=1)
        mem = rnn.layer1(mem)
        mem = torch.tanh(mem)
        memory = mem

        score = rnn.layer2(memory)
        scores.append(score)
    scores = torch.stack(scores, dim=1)
    return scores.argmax(dim=2)

with torch.no_grad():
    scores, memory = rnn(bits,return_memory=True)
    memory7 = memory[:,7,:]
    picks = finish(memory=memory7,bits=bits) #guess even or odd from 8-15
    correct = ans[:,8:] == picks
    correct = correct.float().mean()
    print(correct)

    is_even = ans[:,7] == 0
    bits_even = bits[is_even]
    is_odd = ans[:,7] == 1
    memory7_odd = memory7[is_odd]
    ans_even = ans[is_even,8:]
    swapped = finish(memory=memory7_odd,bits=bits_even)
    swapped_check = swapped == ans_even
    print(swapped_check.float().mean())
        # same parity swap: each even string gets a different even string's memory
    memory7_even = memory7[is_even]
    memory7_stranger = memory7_even[torch.randperm(32768)]

    same = finish(memory=memory7_stranger, bits=bits_even)
    print((same == ans_even).float().mean())




