
import numpy as np

def ranking_score(scores, sick):
    scores = np.asarray(scores)
    sick = np.asarray(sick)

    positive = scores[sick == 1]
    negative = scores[sick == 0]

    if len(positive) == 0 or len(negative) == 0:
        return float('nan')

    wins = np.sum(positive[:, None] > negative)
    ties = np.sum(positive[:, None] == negative)

    auc = (wins + 0.5 * ties) / (len(positive) * len(negative))

    return float(auc)
