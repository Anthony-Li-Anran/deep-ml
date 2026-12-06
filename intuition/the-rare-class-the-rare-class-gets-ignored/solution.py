import numpy as np

def weights(labels):
    # labels: each payment's kind, 0 for honest and 1 for fraud (some shops have a kind 2 too) (a numpy array)
    # return one weight per payment: how much its mistake counts when the model trains
    labels = np.asarray(labels)

    classes, counts = np.unique(labels, return_counts=True)

    n = len(labels)
    k = len(classes)

    class_weights = n / (k * counts)

    weight_map = dict(zip(classes, class_weights))

    return np.array([weight_map[label] for label in labels])
