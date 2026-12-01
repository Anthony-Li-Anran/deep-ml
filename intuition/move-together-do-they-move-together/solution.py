import numpy as np 

def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    return np.corrcoef(xs, ys)[0, 1]

    
