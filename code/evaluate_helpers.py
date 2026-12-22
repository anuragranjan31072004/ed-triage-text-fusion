"""Shared metric functions (AUROC by ranks; step-wise average precision, ties as in scikit-learn)."""
import numpy as np
from scipy.stats import rankdata


def auc(y, p):
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, p):
    y = np.asarray(y); p = np.asarray(p)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind="mergesort"); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]; tp, k = tp[last], k[last]
    prec = tp / k; rec = tp / ys.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))
