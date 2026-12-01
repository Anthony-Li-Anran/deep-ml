import numpy as np 

def wobble_of_average(spread, n):
    # spread: how much one person's answer wobbles, in points (a standard deviation)
    # n: how many people the poll averages
    # return how much the poll's result wobbles
    return spread / np.sqrt(n)
