import torch
import torch.nn as nn
from data import make_bits

class RNN(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.layer1 = nn.Linear(1+hidden_size,hidden_size)
        self.layer2 = nn.Linear(hidden_size,2)

        
    def forward(self,bits,return_memory = False):
        memory = torch.zeros(bits.shape[0],self.hidden_size)
        scores = []
        
        memories = []


        for i in range(bits.shape[1]):
            bits_mem = bits[:,i:i+1]
            mem = torch.cat((bits_mem,memory),dim=1)
            mem = self.layer1(mem)
            mem = torch.tanh(mem)
            memory = mem
            memories.append(memory)
            score = self.layer2(memory)
            scores.append(score)

        if return_memory:
            return torch.stack(scores,dim=1),torch.stack(memories, dim=1)
        else:
            return torch.stack(scores,dim=1)


if __name__ == "__main__":
    g = torch.Generator()
    g.manual_seed(0)
    bits = make_bits(3, 16, g)

    model = RNN(32)

    scores = model(bits)
    print("normal:", scores.shape)

    scores, memories = model(bits, return_memory=True)
    print("scores:", scores.shape)
    print("memories:", memories.shape)
