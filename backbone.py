import random

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch_geometric.data import Data
from torch_geometric.utils import degree as pyg_degree
from torch_geometric.utils import to_scipy_sparse_matrix, to_undirected

from run_pretrain import Model_AD
from Utils.setupGC import PRETRAIN, load_model_pkl

N_RW, N_DG = 32, 32
N_ADAPT = 10


def mean_degree(g: Data) -> float:
    return float(g.edge_index.size(1)) / float(max(g.num_nodes, 1))


def compute_stc_enc(edge_index: torch.Tensor, num_nodes: int, n_rw: int, n_dg: int) -> torch.Tensor:
    SE_rw = torch.zeros(num_nodes, n_rw, dtype=torch.float32)
    SE_dg = torch.zeros(num_nodes, n_dg, dtype=torch.float32)
    if num_nodes == 0:
        return torch.cat([SE_rw, SE_dg], dim=1)
    if edge_index.numel() > 0:
        A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
        deg = pyg_degree(edge_index[0], num_nodes=num_nodes).numpy()
        deg_safe = deg.astype(np.float64)
        deg_safe[deg_safe == 0] = 1.0
        Dinv = sp.diags(1.0 / deg_safe)
        M = A * Dinv
        SE_list = [torch.from_numpy(np.asarray(M.diagonal())).float()]
        M_power = M
        for _ in range(n_rw - 1):
            M_power = M_power * M
            SE_list.append(torch.from_numpy(np.asarray(M_power.diagonal())).float())
        SE_rw = torch.stack(SE_list, dim=-1)
        deg_clip = np.clip(deg, 1, n_dg).astype(np.int64)
    else:
        deg_clip = np.ones(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        SE_dg[i, int(deg_clip[i] - 1)] = 1.0
    return torch.cat([SE_rw, SE_dg], dim=1)


def structure_normalization(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return ((x - mean) / std.clamp_min(.015)).clamp(-5., 5.)


def spectral_energy(x):
    return x[:, 1].sum().clamp_min(1.)


def spectral_energy_normalization(embedding, reference, energy, reference_energy):
    ratio = ((1 + reference_energy / energy) / 2).sqrt()[:, None]
    return F.normalize(embedding, dim=-1) * ratio, F.normalize(reference, dim=-1)


def make_shuffle_negative(
    src_graph: Data, n_rw: int, n_dg: int, mean: torch.Tensor, std: torch.Tensor,
) -> Data:
    n = src_graph.num_nodes
    ei = src_graph.edge_index
    num_dir = ei.size(1)
    if n < 2 or num_dir == 0:
        new_ei = ei.clone()
    else:
        m_und = max(1, num_dir // 2)
        pairs: set[tuple[int, int]] = set()
        guard = 0
        while len(pairs) < m_und and guard < 20 * m_und:
            u = random.randrange(n)
            v = random.randrange(n)
            guard += 1
            if u == v:
                continue
            pairs.add((min(u, v), max(u, v)))
        if not pairs:
            new_ei = ei.clone()
        else:
            flat = []
            for u, v in pairs:
                flat.extend([[u, v], [v, u]])
            new_ei = to_undirected(torch.tensor(flat, dtype=torch.long).t().contiguous())
    x_raw = compute_stc_enc(new_ei, n, n_rw, n_dg)
    return Data(x=structure_normalization(x_raw, mean, std), edge_index=new_ei, energy=spectral_energy(x_raw))


def make_bridge_negative(
    g1: Data, g2: Data, n_rw: int, n_dg: int, mean: torch.Tensor, std: torch.Tensor,
) -> Data:
    n1, n2 = g1.num_nodes, g2.num_nodes
    e1 = g1.edge_index.clone()
    e2 = g2.edge_index + n1
    md = 0.5 * (mean_degree(g1) + mean_degree(g2))
    n_bridge = max(1, int(round(md)))
    extra = []
    for _ in range(n_bridge):
        u = random.randrange(n1)
        v = n1 + random.randrange(n2)
        extra.extend([[u, v], [v, u]])
    eb = torch.tensor(extra, dtype=torch.long).t().contiguous()
    ei = to_undirected(torch.cat([e1, e2, eb], dim=1))
    n_total = n1 + n2
    x_raw = compute_stc_enc(ei, n_total, n_rw, n_dg)
    return Data(x=structure_normalization(x_raw, mean, std), edge_index=ei, energy=spectral_energy(x_raw))


def build_neg_pool(
    adapt_graphs_raw: list[Data],
    n_per_type: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    seed: int,
) -> tuple[list[Data], list[Data]]:
    rng_py = random.getstate()
    rng_np = np.random.get_state()
    rng_torch = torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        k = len(adapt_graphs_raw)
        pool_shuffle: list[Data] = []
        pool_bridge: list[Data] = []
        for _ in range(n_per_type):
            g = adapt_graphs_raw[random.randrange(k)]
            pool_shuffle.append(make_shuffle_negative(g, N_RW, N_DG, mean, std))
        for _ in range(n_per_type):
            if k >= 2:
                a = random.randrange(k)
                b = random.randrange(k - 1)
                if b >= a:
                    b += 1
            else:
                a = b = 0
            pool_bridge.append(
                make_bridge_negative(
                    adapt_graphs_raw[a], adapt_graphs_raw[b], N_RW, N_DG, mean, std,
                ),
            )
    finally:
        random.setstate(rng_py)
        np.random.set_state(rng_np)
        torch.set_rng_state(rng_torch)
    return pool_shuffle, pool_bridge


def regularized_whitening_normalization(train, ridge_ratio=.01):
    center = train.mean(0)
    scale = train.std(0).clip(1e-6)
    x = ((train - center) / scale).clip(-5, 5)
    centered = x - x.mean(axis=0)
    covariance = centered.T @ centered / len(x)
    eigenvalues, basis = np.linalg.eigh(covariance)
    variance = max(eigenvalues.mean(), 1e-12)
    ridge = ridge_ratio * variance
    inv_std = np.sqrt((variance + ridge) / (eigenvalues.clip(0) + ridge))
    transform = (basis * inv_std) @ basis.T
    return x @ transform, transform, scale, center


def fit_head(evidence, support, n, *, optimizer="L-BFGS-B", lr=.01, steps=300):
    pos, neg = evidence[support], evidence[n:]
    train = np.vstack((pos, neg))
    x, transform, scale, center = regularized_whitening_normalization(train)
    y = (np.arange(len(train)) >= len(pos)).astype(float)
    mass = np.where(y == 0, .5 / len(pos), .5 / len(neg))
    anchor = np.full(x.shape[1], .25)

    def objective(w):
        f = x @ w
        bce = mass @ (np.logaddexp(0., f) - y * f)
        grad = x.T @ (mass * (expit(f) - y))
        return bce + .2 * ((w - anchor)**2).sum(), grad + .4 * (w - anchor)

    weights = optimize_head(objective, anchor, optimizer, lr, steps)
    return transform @ weights, scale, center


def optimize_head(objective, anchor, optimizer, lr, steps):
    # Use L-BFGS-B to improve efficiency.
    if optimizer == "L-BFGS-B":
        res = minimize(objective, anchor, method="L-BFGS-B", jac=True, bounds=[(.06, None)] * len(anchor),
                       options={"maxiter": steps})
        if not res.success:
            raise RuntimeError(res.message)
        weights = res.x
    elif optimizer == "Adam":
        if steps < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError("Expected positive steps and a finite positive learning rate.")
        w = torch.tensor(anchor, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        for _ in range(steps):
            _, grad = objective(w.detach().numpy())
            w.grad = torch.from_numpy(grad)
            opt.step()
            with torch.no_grad():
                w.clamp_(min=.06)
        weights = w.detach().numpy()
    else:
        raise ValueError(optimizer)
    return weights


class Model_Finetune(nn.Module):
    def __init__(self, model_dir):
        super().__init__()
        self.model = Model_AD()
        self.model.load_state_dict(load_model_pkl(model_dir / PRETRAIN))
        self.model.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def pool(self, x, sizes, context):
        tokens = self.model.fetch(context)
        encoded, gates = [], []
        for chunk in x.split(32768):
            z = self.model.enc(chunk)
            gate, _ = self.model.node_weights(z, tokens)
            encoded.append(z)
            gates.append(gate)
        gate = torch.cat(gates)
        lengths = torch.tensor(sizes)
        mass = torch.segment_reduce(gate, "sum", lengths=lengths)[:, None]

        def aggregate(v):
            return torch.segment_reduce(v * gate[:, None], "sum", lengths=lengths) / mass

        return aggregate(x), aggregate(torch.cat(encoded)), tokens

    # In extended version, we further refine the implementation of discrepancy design to enhance performance.
    @staticmethod
    def discrepancy(raw, hidden, tokens, context, anchors, energy, reference_energy):
        prior = 1. - F.cosine_similarity(hidden, tokens.mean(0)[None], dim=-1)
        q = anchors.mean(0)
        k = len(anchors)
        unit = F.normalize(anchors)
        similarities = F.normalize(hidden) @ unit.T
        pair = (unit @ unit.T)[~torch.eye(k, dtype=torch.bool)].sort().values
        query = similarities.sort(-1).values.repeat_interleave(k - 1, dim=-1)
        w1 = (query - pair[None, :]).abs().mean(-1)
        domain, domain_ref = spectral_energy_normalization(raw, context, energy, reference_energy)
        category, class_ref = spectral_energy_normalization(hidden, q, energy, reference_energy)
        evidence = torch.stack([prior,
                                1 - F.cosine_similarity(raw, context[None]),
                                (domain - domain_ref).norm(dim=-1),
                                1 - F.cosine_similarity(hidden, q[None]),
                                (category - class_ref).norm(dim=-1), w1], dim=1)
        return evidence.numpy().astype(float)

    def adapt(self, graphs, support, raw_support, optimizer, lr, steps, seed):
        all_x = torch.cat(graphs)
        mean, std = all_x.mean(0), all_x.std(0)
        x = structure_normalization(all_x, mean, std)
        sizes = list(map(len, graphs))
        xs = x.split(sizes)
        context = torch.stack([xs[i].mean(0) for i in support]).mean(0)
        left, right = build_neg_pool(raw_support, N_ADAPT, mean, std, seed)
        pseudo = [g.x for g in left + right]
        energy = torch.stack([spectral_energy(g) for g in graphs] + [g.energy for g in left + right])
        reference_energy = energy[support].reciprocal().mean().reciprocal()
        sizes.extend(map(len, pseudo))
        raw, hidden, tokens = self.pool(torch.cat([x] + pseudo), sizes, context)
        anchors = hidden[support]
        evidence = self.discrepancy(raw, hidden, tokens, context, anchors, energy, reference_energy)
        w, scale, center = fit_head(evidence, support, len(graphs), optimizer=optimizer, lr=lr, steps=steps)
        return {"context": context, "anchors": anchors, "center": torch.from_numpy(center),
                "scale": torch.from_numpy(scale), "weight": torch.from_numpy(w),
                "reference_energy": reference_energy}

    @torch.no_grad()
    def forward(self, graphs, state):
        x = torch.cat(graphs)
        x = structure_normalization(x, x.mean(0), x.std(0))
        context = state["context"]
        energy = torch.stack([spectral_energy(g) for g in graphs])
        raw, hidden, tokens = self.pool(x, list(map(len, graphs)), context)
        evidence = self.discrepancy(raw, hidden, tokens, context, state["anchors"],
                                    energy, state["reference_energy"])
        return self.score_discrepancy(evidence, state)

    @staticmethod
    def score_discrepancy(evidence, state):
        z = ((evidence - state["center"].numpy()) / state["scale"].numpy()).clip(-5, 5)
        logits = z @ state["weight"].numpy()
        scores = (rankdata(logits) - .5) / len(logits) - .5
        return (scores - scores.mean()) / scores.std().clip(1e-8)


def evaluate(labels, scores):
    return 100 * roc_auc_score(labels, scores), 100 * average_precision_score(labels, scores)


def print_metrics(name, metrics):
    auroc, auprc = metrics
    print(f"{name}  AUROC {auroc:.6f}  AUPRC {auprc:.6f}", flush=True)
