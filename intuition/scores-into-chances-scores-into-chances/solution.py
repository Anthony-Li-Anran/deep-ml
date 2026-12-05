import numpy as np

def chances(scores):
    # scores: one number per option, any size, can be negative
    # return one chance per option
    exp_scores = np.exp(scores - np.max(scores))
    
    return exp_scores / np.sum(exp_scores)