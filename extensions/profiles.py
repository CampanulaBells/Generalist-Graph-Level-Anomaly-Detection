from collections import Counter

import numpy as np
import torch
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize

from backbone import N_RW, spectral_energy_normalization, structure_normalization


def empirical_normalization(x, n):
    result = np.empty(x.shape, dtype=np.float64)
    for j, column in enumerate(x.T):
        reference = np.sort(column[:n])
        left = reference.searchsorted(column, side="left")
        right = reference.searchsorted(column, side="right")
        result[:, j] = (left + right) / (2 * n) - .5
    return result


def profile_normalization(features, n, support, energy, reference_energy, *, similarity=False):
    x = torch.as_tensor(features, dtype=torch.float64)
    z = structure_normalization(x, x[:n].mean(0), x[:n].std(0))
    if similarity:
        z = z - z[:n].amin(0)
    else:
        z = torch.from_numpy(empirical_normalization(z.numpy(), n) + .5)
    scaled, _ = spectral_energy_normalization(z, z[support].mean(0), energy, reference_energy)
    return scaled.numpy()


def profile_distance(z, n):
    if z.shape[1] > 150:
        squared = (z * z).sum(1)
        gram = np.empty((len(z), n))
        gram[:n] = z[:n] @ z[:n].T
        gram[n:] = z[n:] @ z[:n].T
        distance = np.maximum(squared[:, None] + squared[None, :n] - 2 * gram, 0.)
        np.fill_diagonal(distance, 0.)
    else:
        distance = cdist(z, z[:n], metric="sqeuclidean")
    return distance / max(distance[:n].mean(), 1e-10)


def walk_distances(graphs, nodes, batch, n, normalize_profile):
    moments = torch.stack([x.mean(0) for x in nodes]).numpy()
    spread = torch.stack([x[:, 1:N_RW].std(0, correction=0) for x in nodes]).numpy()
    walk = np.column_stack((moments[:, 1:N_RW], spread))
    sizes = np.array([len(x) for x in batch])[:, None]
    edges = np.array([g.edge_index.size(1) for g in graphs])
    degrees = torch.stack([x[:, N_RW:].sum(0) for x in batch]).numpy()
    volume = np.column_stack((sizes, edges, sizes * walk, degrees))
    return tuple(profile_distance(empirical_normalization(normalize_profile(p), n), n)
                 for p in (walk, volume))


def attribute_normalization(attributes, n):
    batch = [torch.as_tensor(x) for x in attributes]
    real = torch.cat(batch[:n])
    x = structure_normalization(torch.cat(batch), real.mean(0), real.std(0))
    parts = x.split(list(map(len, batch)))
    return torch.stack([torch.cat((p.mean(0), p.std(0, correction=0))) for p in parts])


def attribute_distance(graphs, types, attributes, n, normalize_profile):
    histograms, patterns = [], []
    for i, graph in enumerate(graphs):
        src, dst = graph.edge_index.numpy()
        adj = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(graph.num_nodes,) * 2)
        codes = types[i] if types is not None else np.diff(adj.indptr)
        histograms.append(Counter(codes))
        neighbors = codes[adj.indices]
        patterns.append(Counter((label, tuple(sorted(neighbors[a:b])))
                                for label, a, b in zip(codes, adj.indptr[:-1], adj.indptr[1:])))
    encoder = DictVectorizer(sparse=False).fit(histograms[:n])
    feature = profile_distance(normalize_profile(encoder.transform(histograms)), n)
    if attributes is not None:
        numeric = normalize_profile(attribute_normalization(attributes, n))
        feature = (feature + profile_distance(numeric, n)) / 2
    vectors = normalize(DictVectorizer().fit_transform(patterns))
    context = (vectors @ vectors[:n].T).toarray().clip(0, 1)
    context = normalize_profile(context, similarity=True)
    return (feature + profile_distance(context, n)) / 2


def reference_discrepancy(distance, support):
    n = distance.shape[1]
    d = distance.copy()
    np.fill_diagonal(d, np.inf)
    reference = np.sort(d[:, support], axis=1)[:, :-1].mean(1)
    local = np.partition(d, 1, axis=1)[:, :2].mean(1)
    np.fill_diagonal(d, 0)
    population = d.sum(1) / np.where(np.arange(len(d)) < n, n - 1, n)
    scale = population + .01 * population[:n].mean() + 1e-10
    return local / scale, reference / scale - local / scale


def hypergraph_discrepancy_propagation(evidence, distance, k):
    n = distance.shape[1]
    distance = distance.copy()
    np.fill_diagonal(distance, np.inf)
    radius = np.partition(distance, k - 1, axis=1)[:, k - 1, None]
    inside, boundary = distance < radius, distance == radius
    share = (k - inside.sum(1, keepdims=True)) / boundary.sum(1, keepdims=True)
    weights = sparse.csr_matrix((inside + boundary * share) / k)
    return (evidence + weights @ evidence[:n]) / 2


def joint_discrepancy(original, distances, support):
    n, k = distances[0].shape[1], len(support)
    local, residual = zip(*(reference_discrepancy(d, support) for d in distances))
    evidence = empirical_normalization(np.column_stack((original, *local, *residual)), n)
    split = original.shape[1]
    combined = sum(distances) / len(distances)
    for _ in range(2):
        evidence[:, :split] = hypergraph_discrepancy_propagation(evidence[:, :split], distances[0], k)
    for j, distance in enumerate(distances):
        cols = [split + j, split + j + len(distances)]
        evidence[:, cols] = hypergraph_discrepancy_propagation(evidence[:, cols], distance, k)
    evidence[:, split:] = hypergraph_discrepancy_propagation(evidence[:, split:], combined, k)
    return evidence
