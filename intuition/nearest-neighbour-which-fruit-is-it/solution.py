import numpy as np

def classify(point, known_points, labels):
    # point: a new fruit, [size, redness]
    # known_points: fruits you already know, one [size, redness] each
    # labels: their names, e.g. "apple"
    # return the label of the known fruit it's most like
    distances = []
    for known_point in known_points:
        distances.append(sum((a-b)**2 for a, b in zip(point, known_point)))

    idx = np.argmin(distances)

    return labels[idx]