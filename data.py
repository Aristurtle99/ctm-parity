import torch

def make_bits(batch_size, length, generator):
    bits = torch.randint(0,2,(batch_size,length),generator=generator)
    bits = (bits*2)-1 #tensor of -1 and 1
    bits = bits.float()
    return bits

def running_parity(bits):
    
    
    count = torch.cumsum((1-bits)/2,dim = 1)
    
    odd_eve = torch.tensor(bits.shape[1])
    odd_eve = count%2

    return odd_eve.long()




    

