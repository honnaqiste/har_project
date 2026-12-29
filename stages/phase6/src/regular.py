import numpy as np
from mkl import predict_gram


def scores(d, n, y, g, c, b):
    k = np.exp(-b * d)
    return predict_gram(k[:n], k[n:], y, g, c)
