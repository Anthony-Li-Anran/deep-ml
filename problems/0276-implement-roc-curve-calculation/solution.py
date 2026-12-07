import numpy as np

def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute ROC curve points (FPR, TPR) for binary classification.
    
    Args:
        y_true: Binary ground truth labels (0 or 1)
        y_scores: Predicted scores/probabilities for the positive class
    
    Returns:
        Tuple of (fpr, tpr) where each is a list of floats
    """
    # Your code here
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    # 按预测分数从高到低排序
    sorted_indices = np.argsort(y_scores)[::-1]
    y_true = y_true[sorted_indices]
    y_scores = y_scores[sorted_indices]

    # 统计正负样本数量
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    # 初始点：(0, 0)
    tpr = [0.0]
    fpr = [0.0]

    TP = 0
    FP = 0

    # 逐个处理预测结果
    for i in range(len(y_true)):
        if y_true[i] == 1:
            TP += 1
        else:
            FP += 1

        # 相同分数只在最后一个样本处更新
        if i == len(y_true) - 1 or y_scores[i] != y_scores[i + 1]:
            tpr.append(TP / P if P > 0 else 0.0)
            fpr.append(FP / N if N > 0 else 0.0)

    return fpr, tpr
    

                    
