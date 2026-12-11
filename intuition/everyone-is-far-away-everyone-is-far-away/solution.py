import numpy as np

def keep_dims(points, labels):
    # points: the known coins, one row each, 300 scanner readings across (a numpy array)
    # labels: each coin's kind, 1 for fake and 0 for real (a numpy array)
    # return the readings to keep: a list of column numbers, e.g. [3, 41, 97]
    real = points[labels == 0]
    fake = points[labels == 1]

    # 计算两类样本在各维度上的均值和方差
    mean_real = np.mean(real, axis=0)
    mean_fake = np.mean(fake, axis=0)

    var_real = np.var(real, axis=0)
    var_fake = np.var(fake, axis=0)

    # Fisher Score
    scores = (mean_real - mean_fake)**2 / (
        var_real + var_fake + 1e-10
    )

    return np.argsort(scores)[-3:][::-1].tolist()
