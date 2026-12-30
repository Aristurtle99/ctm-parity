import torch
from itertools import product
from data import running_parity
from rnn import RNN
rnn = RNN(hidden_size=32)
def all_strings(length):
    pos_comb = product([1.,-1.],repeat = length) #gives all possible combinations of a string of length 'length' containing 1 and -1
    pos_comb_list = list(pos_comb)
    pos_comb_tensor = torch.tensor(pos_comb_list)

    return pos_comb_tensor

def evaluate(model,bits):
    with torch.no_grad():
        ans = running_parity(bits) #actual answers
        scores = model(bits) #predicted answers
        argmax_scores = torch.argmax(scores,dim=2) #argMMMAXED
        correct = ans == argmax_scores #true false tensor
        string_check = correct.all(dim=1).float().mean()
        pos_check = correct.float().mean(dim=0)

        return string_check,pos_check

if __name__ == "__main__":
    torch.manual_seed(0)
    rnn = RNN(hidden_size=32)
    untrained = evaluate(rnn,all_strings(16))
    print(f"untrained - {untrained}")
    rnn_trained = RNN(hidden_size=32)
    rnn_trained.load_state_dict(torch.load("checkpoints/rnn/rnn_seed0.pt"))
    trained_string,trained_pos = evaluate(rnn_trained,all_strings(16))
    print(f"trained(string) - {trained_string}, trained(pos)- {trained_pos}")





    


    
    
