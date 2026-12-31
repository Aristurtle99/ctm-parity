import torch
from data import make_bits, running_parity
from model import CTM
from torch.distributions import Categorical

g = torch.Generator()
g.manual_seed(67)
bits = make_bits(1000,16,g)

ctm = CTM(16, 64, 128, 4, 8, 8, 16, 20)
ctm.load_state_dict(torch.load("checkpoints/ctm/ctm_16bits_seed25.pt"))
ctm.eval()

with torch.no_grad():
    ans = running_parity(bits=bits)
    scores,wei = ctm(bits)#1000,20,16,2 and 1000,20,4,16
    hidden_scores,hidden_wei = ctm(bits,hide=[14,15],blind_ticks=range(0,10))#same shapes, bits 14 and 15 hidden on ticks 0 to 9

#print(scores.shape)
def score(scores,ans): 
    probs = torch.softmax(scores,dim=-1)#1000,20,16,2
    dist_probs = Categorical(probs=probs)
    entropy = dist_probs.entropy()#1000,20,16
    mean = entropy.mean(dim=-1)#1000,20
    ticks = torch.argmin(mean,dim=-1) #1000,

    row = torch.arange(0,1000)
    surest_scores = scores[row,ticks]
    predicted = torch.argmax(surest_scores,dim=-1)

    true_false = predicted == ans
    comparision = true_false.float()
    comparision = comparision.mean(dim=0)
    percentage_correct = comparision*100

    return percentage_correct

print("normal", score(scores,ans))
print("hidden", score(hidden_scores,ans))

#did the hiding work? biggest weight on bits 14 and 15, over all strings and heads
print("tick 0 ", hidden_wei[:,0,:,14:16].max())#must be exactly 0
print("tick 15", hidden_wei[:,15,:,14:16].max())#visible again, so above 0
#all before 14 and 15 dont need em and all after need em, it drops.









