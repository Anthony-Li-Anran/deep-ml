import math

def uncertainty(chances):
    # chances: one chance per outcome, adding up to 1
    # return how uncertain the outcome is (0 = you already know)
    return -sum(p * math.log2(p) for p in chances if p > 0)