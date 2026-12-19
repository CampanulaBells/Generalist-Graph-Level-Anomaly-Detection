import numpy as np


def contrast_discrepancy(features, n, reference, split):
    population = features[:n]
    center = population.mean(0)
    scale = population.std(0).clip(1e-6)
    scale[:split] *= np.sqrt(split)
    scale[split:] *= np.sqrt(features.shape[1] - split)
    direction = (reference - center) / scale
    displacement = (reference - features) / scale
    return np.maximum((displacement * direction).sum(1), 0.)
