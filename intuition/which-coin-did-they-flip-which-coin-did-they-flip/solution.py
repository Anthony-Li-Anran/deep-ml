import numpy as np

def most_likely_coin(flips, coins):
    # flips: what the magician threw, in order: 1 = heads, 0 = tails (a list)
    # coins: each coin's chance of landing heads, e.g. [0.3, 0.9] (a list)
    # return the position in coins of the coin most likely to have thrown these flips, e.g. 0
    heads = sum(flips)
    tails = len(flips) - heads

    log_probs = [
        heads * np.log(p) + tails * np.log1p(-p)
        if 0 < p < 1 else (
            0 if (p == 1 and tails == 0) or (p == 0 and heads == 0)
            else -np.inf
        )
        for p in coins
    ]

    return int(np.argmax(log_probs))
