import numpy as np

def matrixmul(a:list[list[int|float]],
              b:list[list[int|float]])-> list[list[int|float]]:
    if np.shape(a)[1] == np.shape(b)[0]:
        c = np.dot(a,b)
    else:
        c = -1
    return c