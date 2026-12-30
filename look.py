import torch
from data import running_parity
from rnn import RNN
from evaluate import all_strings
torch.set_printoptions(precision=2, sci_mode=False)
rnn = RNN(hidden_size=32)
rnn.load_state_dict(torch.load("checkpoints/rnn/rnn_seed0.pt"))
bits = all_strings(16)

with torch.no_grad():
    scores, memory = rnn(bits,return_memory=True)

    ans = running_parity(bits)
    ans = ans[:,7]
    memory = memory[:,7,:] #picking out position 7



    odd = memory[ans == 1]
    even = memory[ans == 0]

    print(odd.shape)
    print(even.shape)

    avg_odd = odd.mean(dim=0) #32 averaged out values of each neuron 
    avg_even = even.mean(dim=0) #32 averaged out values of each neuron 

    gap = abs(avg_odd-avg_even)
    print(gap)
    # scrambled check: same steps, but with random groups
    fake_ans = ans[torch.randperm(65536)]

    fake_odd = memory[fake_ans == 1]
    fake_even = memory[fake_ans == 0]

    fake_gap = fake_odd.mean(dim=0) - fake_even.mean(dim=0)
    print("scrambled gaps:", fake_gap.abs())





    