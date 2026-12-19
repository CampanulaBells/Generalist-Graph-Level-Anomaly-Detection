import random
from collections import deque

import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph, to_undirected

from backbone import N_DG, N_RW, compute_stc_enc, make_shuffle_negative


def crop_graph(graph, fraction, rng):
    n = graph.num_nodes
    if n < 3:
        return None
    limit = min(n - 1, max(2, round(n * fraction)))
    neighbors = [[] for _ in range(n)]
    for u, v in graph.edge_index.t().tolist():
        neighbors[u].append(v)
    starts = [i for i, row in enumerate(neighbors) if row]
    if not starts:
        return None
    queue = deque([rng.choice(starts)])
    seen = set(queue)
    while queue and len(seen) < limit:
        row = neighbors[queue.popleft()]
        rng.shuffle(row)
        for v in row:
            if v not in seen:
                queue.append(v)
                seen.add(v)
                if len(seen) == limit:
                    break
    if len(seen) < 2:
        return None
    nodes = torch.tensor(sorted(seen), dtype=torch.long)
    edges, _ = subgraph(nodes, graph.edge_index, relabel_nodes=True, num_nodes=n)
    return Data(edge_index=edges, num_nodes=len(nodes), subset=nodes)


def degree_preserving_view(graph, rng):
    edges = [(u, v) for u, v in graph.edge_index.t().tolist() if u < v]
    if len(edges) < 2:
        return None
    original = set(edges)
    current = set(edges)
    budget = max(1, len(edges) // 5)
    for _ in range(4 * len(edges)):
        i, j = rng.sample(range(len(edges)), 2)
        a, b = edges[i]
        c, d = edges[j]
        if len({a, b, c, d}) != 4:
            continue
        if rng.random() < .5:
            c, d = d, c
        left = (min(a, c), max(a, c))
        right = (min(b, d), max(b, d))
        if left in current or right in current:
            continue
        current.remove(edges[i])
        current.remove(edges[j])
        current.update((left, right))
        edges[i], edges[j] = left, right
        budget -= 1
        if budget == 0:
            break
    if current == original:
        return None
    edge_index = to_undirected(torch.tensor(edges, dtype=torch.long).t().contiguous())
    return Data(edge_index=edge_index, num_nodes=graph.num_nodes)


def paired_views(graphs, seed):
    rng = random.Random(seed)
    positives, negatives = [], []
    for index, graph in enumerate(graphs):
        view = degree_preserving_view(graph, rng)
        crop = crop_graph(graph, .7, rng)
        if view is not None and crop is not None:
            view.source = crop.source = index
            positives.append(view)
            negatives.append(crop)
    return positives, negatives


def paired_graphs(graphs, seed):
    positives, negatives = paired_views(graphs, seed)
    for g in positives + negatives:
        g.x = compute_stc_enc(g.edge_index, g.num_nodes, N_RW, N_DG)

    mean, std = torch.zeros(N_RW + N_DG), torch.ones(N_RW + N_DG)
    state = random.getstate()
    random.seed(seed)
    try:
        shuffle = [make_shuffle_negative(g, N_RW, N_DG, mean, std) for g in graphs]
    finally:
        random.setstate(state)
    for i, graph in enumerate(shuffle):
        graph.source = i
    return positives, shuffle + negatives
