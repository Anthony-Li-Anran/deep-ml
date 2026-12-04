from math import lgamma, exp, log


def log_beta(a, b):
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def posterior_params(successes, trials, alpha_prior=1.0, beta_prior=1.0):
    return alpha_prior + successes, beta_prior + trials - successes


def prob_b_beats_a(a_A, b_A, a_B, b_B):
    p = 0.0
    for i in range(int(a_B)):
        p += exp(
            log_beta(a_A + i, b_A + b_B)
            - log(b_B + i)
            - log_beta(1 + i, b_B)
            - log_beta(a_A, b_A)
        )
    return p


def expected_loss(a_A, b_A, a_B, b_B):
    mean_A = a_A / (a_A + b_A)
    mean_B = a_B / (a_B + b_B)

    loss_A = (
        mean_B * prob_b_beats_a(a_A, b_A, a_B + 1, b_B)
        - mean_A * prob_b_beats_a(a_A + 1, b_A, a_B, b_B)
    )

    loss_B = loss_A + mean_A - mean_B

    return max(0.0, loss_A), max(0.0, loss_B)


def decide(a_A, b_A, a_B, b_B, threshold):
    loss_A, loss_B = expected_loss(a_A, b_A, a_B, b_B)

    if min(loss_A, loss_B) > threshold:
        return 'continue'

    return 'A' if loss_A <= loss_B else 'B'