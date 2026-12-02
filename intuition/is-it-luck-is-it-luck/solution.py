import math

def surprise(heads, flips):
    # heads: how many of the flips came up heads
    # flips: how many times the coin was flipped
    # return 1 if a fair coin would do this easily, near 0 if it's very surprising
    k = min(heads, flips - heads)

    p = sum(
        math.comb(flips, i) * 0.5**flips
        for i in range(k + 1)
    )

    return min(1.0, 2 * p)
