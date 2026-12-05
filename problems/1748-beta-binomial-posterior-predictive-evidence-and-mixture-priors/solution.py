from math import lgamma, comb, log, exp

def log_beta(a, b):
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def beta_binom_pmf(x, M, a, b):
    return comb(M, x) * exp(
        log_beta(a + x, b + M - x) - log_beta(a, b)
    )


def plugin_pmf(x, M, theta):
    return comb(M, x) * theta**x * (1 - theta)**(M - x)


def log_evidence(N1, N0, a, b):
    return log_beta(a + N1, b + N0) - log_beta(a, b)


def mixture_posterior(weights, components, N1, N0):
    log_weights = [
        log(w) + log_evidence(N1, N0, a, b)
        if w > 0 else float("-inf")
        for w, (a, b) in zip(weights, components)
    ]

    m = max(log_weights)
    unnormalized = [exp(v - m) for v in log_weights]
    total = sum(unnormalized)

    post_weights = [w / total for w in unnormalized]
    post_components = [
        (a + N1, b + N0) for a, b in components
    ]

    return post_weights, post_components


def mixture_prob_above(weights, components, t):
    from scipy.special import betaincc

    return float(sum(
        w * betaincc(a, b, t)
        for w, (a, b) in zip(weights, components)
    ))