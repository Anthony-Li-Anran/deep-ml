import math

def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0

    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    return -sum(
        (count / n) * math.log2(count / n)
        for count in counts.values()
    )

def split_score(left, right):
    # left, right: the labels ("toxic" or "safe") on each side
    # return how many yes/no questions the split saved, on average
    n = len(left) + len(right)

    if n == 0:
        return 0.0

    parent = left + right

    return (
        entropy(parent)
        - len(left) / n * entropy(left)
        - len(right) / n * entropy(right)
    )
    