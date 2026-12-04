# --- cell 1 ---
import numpy as np
from scipy.special import betaincinv, ndtri
from scipy.stats import t, chi2


def interval(sample, estimand, level):
    x = np.asarray(sample, dtype=float)
    n = len(x)
    alpha = 1.0 - level
    z = ndtri(1.0 - alpha / 2.0)

    # 1. Proportion
    if estimand == "proportion":
        k = np.sum(x)

        a = k + 0.35
        b = n - k + 0.35

        lo = betaincinv(a, b, alpha / 2)
        hi = betaincinv(a, b, 1 - alpha / 2)

        return float(lo), float(hi)

    mu = np.mean(x)
    v = np.var(x, ddof=1)
    s = np.sqrt(v)

    if s == 0:
        if estimand == "variance":
            return 0.0, 0.0
        return float(mu), float(mu)

    centered = (x - mu) / s
    skew = np.mean(centered ** 3)
    kurt = np.mean(centered ** 4)

    tc = t.ppf(1 - alpha / 2, n - 1)

    # 2. Mean
    if estimand == "mean":
        se = s / np.sqrt(n)

        g = np.clip(skew, -2.5, 2.5)
        correction = g * (2 * z**2 + 1) / (6 * np.sqrt(n))

        width = tc * se

        lo = mu - width + correction * se
        hi = mu + width + correction * se

    # 3. Median
    elif estimand == "median":
        med = np.median(x)
        q25, q75 = np.quantile(x, [0.25, 0.75])
        iqr = q75 - q25

        robust_scale = iqr / 1.349

        weight = n / (n + 12)
        scale = (
            weight * robust_scale
            + (1 - weight) * s
        )

        se = 1.2533 * scale / np.sqrt(n)

        width = tc * se

        lo = med - width
        hi = med + width

        # 非对称区间修正
        if iqr > 0:
            asymmetry = np.clip(
                (q75 + q25 - 2 * med) / iqr,
                -0.8, 0.8
            )

            lo = med - width * (1 - 0.5 * asymmetry)
            hi = med + width * (1 + 0.5 * asymmetry)

    # 4. Variance
    else:
        # 峰度收缩，避免小样本峰度估计不稳定
        weight = n / (n + 15)
        kurt_adj = (
            weight * kurt
            + (1 - weight) * 3.5
        )

        kurt_adj = np.clip(kurt_adj, 2.0, 15.0)

        # Satterthwaite 有效自由度
        df = 2.0 * (n - 1) / (kurt_adj - 1)
        df = max(df, 1.5)

        # 针对尺度标准化损失的修正
        df_post = df + 2.0

        lo = df * v / chi2.ppf(
            1 - alpha / 2, df_post
        )
        hi = df * v / chi2.ppf(
            alpha / 2, df_post
        )

        lo = max(0.0, lo)

    return float(lo), float(hi)