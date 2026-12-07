import numpy as np

def calculate_auc(y_true, y_scores):
    """
    Calculate the Area Under the ROC Curve (AUC).
    
    Args:
        y_true: List or array of binary ground truth labels (0 or 1)
        y_scores: List or array of predicted probabilities or confidence scores
        
    Returns:
        AUC value as a float
    """
    # Your code here
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    # 按预测分数从高到低排序
    indices = np.argsort(y_scores)[::-1]
    y_true = y_true[indices]
    y_scores = y_scores[indices]

    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    if P == 0 or N == 0:
        return 0.0

    TP = 0
    FP = 0
    tpr = [0.0]
    fpr = [0.0]

    for i in range(len(y_true)):
        if y_true[i] == 1:
            TP += 1
        else:
            FP += 1

        if i == len(y_true) - 1 or y_scores[i] != y_scores[i + 1]:
            tpr.append(TP / P)
            fpr.append(FP / N)

    # 梯形积分
    auc = 0.0
    for i in range(1, len(fpr)):
        auc += (tpr[i] + tpr[i-1]) / 2 * (fpr[i] - fpr[i-1])

    return float(auc)