def expected_retest(first, second, score):
    # first: each student's score on test 1 (a list)
    # second: the same students' scores on test 2, in the same order (a list)
    # score: a test-1 score, e.g. 55
    # return the expected test-2 score of a student who scored that on test 1, e.g. 61.0
    n = len(first)

    x_mean = sum(first) / n
    y_mean = sum(second) / n

    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(first, second)
    )

    denominator = sum(
        (x - x_mean) ** 2 for x in first
    )

    if denominator == 0:
        return y_mean

    beta = numerator / denominator

    return y_mean + beta * (score - x_mean)