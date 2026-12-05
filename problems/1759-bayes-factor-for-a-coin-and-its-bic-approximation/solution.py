from math import lgamma, log, exp

def log_evidence_fair(N):
    return -N * log(2)


def log_evidence_beta(N1, N0, a1=1.0, a0=1.0):
    return (
        lgamma(N1 + a1)
        + lgamma(N0 + a0)
        - lgamma(N1 + N0 + a1 + a0)
        - lgamma(a1)
        - lgamma(a0)
        + lgamma(a1 + a0)
    )


def bayes_factor(N1, N0, a1=1.0, a0=1.0):
    return exp(
        log_evidence_beta(N1, N0, a1, a0)
        - log_evidence_fair(N1 + N0)
    )


def jeffreys_label(bf):
    model = "M1" if bf >= 1 else "M0"
    strength = bf if bf >= 1 else 1 / bf

    if strength < 3:
        return f"weak {model}"
    elif strength < 10:
        return f"moderate {model}"
    elif strength < 30:
        return f"strong {model}"
    elif strength < 100:
        return f"very strong {model}"
    else:
        return f"decisive {model}"


def bic_log_evidence(N1, N0):
    N = N1 + N0
    if N == 0:
        return 0.0

    theta = N1 / N

    ll = 0.0
    if N1 > 0:
        ll += N1 * log(theta)
    if N0 > 0:
        ll += N0 * log(1 - theta)

    return ll - 0.5 * log(N)