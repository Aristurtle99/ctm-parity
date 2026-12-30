import torch
import torch.nn.functional as F
from data import make_bits, running_parity
from rnn import RNN

STEPS = 2000
torch.manual_seed(0)
rnn = RNN(hidden_size=32)


#data seed
g = torch.Generator()
g.manual_seed(67)

opt = torch.optim.Adam(rnn.parameters(),lr=0.003)

for i in range(STEPS):
    bits = make_bits(64,16,g)
    ans = running_parity(bits)
    scores = rnn(bits)
    loss = F.cross_entropy(scores.reshape(64*16,2),ans.reshape(1024,))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i % 100 == 0:
        print(i, loss.item())
torch.save(rnn.state_dict(), "checkpoints/rnn/rnn_seed0.pt")





