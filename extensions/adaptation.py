import numpy as np
from scipy.special import expit

from backbone import optimize_head, regularized_whitening_normalization


def grouped_penalty(w, anchor):
    blocks = w[-6:].reshape(2, 3)
    centers = (blocks.sum(1, keepdims=True) + anchor[-1]) / (blocks.shape[1] + 1)
    diff = w - anchor
    diff[-6:] = (blocks - centers).ravel()
    return (w - anchor) @ diff, 2 * diff


def fit_profile_head(train, margin, optimizer, lr, steps):
    if len(train) % 2 or not np.isfinite(margin):
        raise ValueError("Expected paired samples and a finite margin.")
    x, transform, scale, center = regularized_whitening_normalization(train, ridge_ratio=1.)
    n = len(x) // 2
    y = (np.arange(len(x)) >= n).astype(float)
    anchor = np.full(x.shape[1], .25)
    changes = np.abs(x[n:, -6:] - x[:n, -6:]).reshape(n, 2, 3).mean(2)
    changes[:, 1] *= -1

    def objective(w):
        logits = x @ w
        bce = np.mean(np.logaddexp(0., logits) - y * logits)
        grad = x.T @ (expit(logits) - y) / len(y)
        error = changes @ w[-6:].reshape(2, 3).sum(1) - margin
        grad[-6:] += np.repeat(changes.T @ error / n, 3)
        penalty, derivative = grouped_penalty(w, anchor)
        loss = bce + .5 * np.mean(error**2) + .2 * penalty
        return loss, grad + .2 * derivative

    weights = optimize_head(objective, anchor, optimizer, lr, steps)
    return transform @ weights, scale, center
