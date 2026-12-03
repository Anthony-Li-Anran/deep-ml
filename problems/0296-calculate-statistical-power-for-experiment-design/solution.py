import math

def calculate_power(effect_size: float, sample_size_per_group: int, alpha: float = 0.05, two_tailed: bool = True) -> float:
    """
    Calculate statistical power for a two-sample z-test.
    
    Parameters:
    effect_size: Cohen's d (standardized effect size)
    sample_size_per_group: Number of observations per group
    alpha: Significance level (default 0.05)
    two_tailed: Whether the test is two-tailed (default True)
    
    Returns:
    Statistical power as a float rounded to 4 decimal places
    """
    # Your code here


    # 标准正态分布 CDF
    def normal_cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    # 标准正态分布逆 CDF（二分法）
    def normal_ppf(p):
        low, high = -10.0, 10.0

        for _ in range(100):
            mid = (low + high) / 2

            if normal_cdf(mid) < p:
                low = mid
            else:
                high = mid

        return (low + high) / 2

    delta = abs(effect_size) * math.sqrt(sample_size_per_group / 2)

    if two_tailed:
        z = normal_ppf(1 - alpha / 2)
        power = 1 - normal_cdf(z - delta) + normal_cdf(-z - delta)
    else:
        z = normal_ppf(1 - alpha)
        power = 1 - normal_cdf(z - delta)

    return round(power, 4)