import torch
from data import make_bits, running_parity

def test_known_answer():
    bits = torch.tensor([[1,-1,-1,1,-1]])
    parity = running_parity(bits)
    sol = torch.tensor([[0,1,0,0,1]])
    assert torch.equal(parity,sol)
        
def test_shapes_types():
    g = torch.Generator()
    g.manual_seed(0)
    bits = make_bits(3,5,g)
    ans = running_parity(bits)

    assert bits.shape == (3,5)
    assert ans.shape == (3,5)
    assert bits.dtype == torch.float32
    assert ans.dtype== torch.int64

def test_seed():
    a = torch.Generator()
    b = torch.Generator()
    c = torch.Generator()
    a.manual_seed(1)
    b.manual_seed(2)
    c.manual_seed(1)
    bits_a = make_bits(10,16,a)
    bits_b = make_bits(10,16,b)
    bits_c = make_bits(10,16,c)

    assert torch.equal(bits_a,bits_c)
    assert not torch.equal(bits_a,bits_b)

def test_balance():
    g = torch.Generator()
    g.manual_seed(1)

    bits = make_bits(10000,16,g)
    avg = bits.mean()

    assert abs(avg)<0.02

def test_flip():
    g = torch.Generator()
    g.manual_seed(1)

    bits = make_bits(1,16,g)
    bits_cpy = bits.clone()

    bits_cpy[0,7] = -bits_cpy[0,7]

    ans = running_parity(bits)
    ans_cpy = running_parity(bits_cpy)

    assert torch.equal(ans[0,0:7],ans_cpy[0,0:7])
    assert (ans[0, 7:] != ans_cpy[0, 7:]).all()


if __name__ == "__main__":
    test_known_answer()
    test_shapes_types()
    test_seed()
    test_balance()
    test_flip()
    print("all passed")
