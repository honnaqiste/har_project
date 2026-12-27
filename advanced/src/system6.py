from scipy.special import expit


def eligible(y):
    return (y == 3) | (y == 4)


def substitute(pred, margin):
    # Continuous decision score. No true class or target cohort statistic.
    out = pred.copy()
    q = eligible(pred.argmax(1))
    s = expit(4 * margin[q])
    out[q, 3] = s
    out[q, 4] = 1 - s
    return out
