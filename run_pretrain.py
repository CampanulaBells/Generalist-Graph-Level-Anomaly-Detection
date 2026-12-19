import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_undirected

from Utils.setupGC import DATA_DIR, ROOT, PRETRAIN, SOURCES, load_features, load_graphs_raw, save_model_pkl

TRAIN_DATASETS = SOURCES
LAMBDA_MASK = 1.0
LAMBDA_SPARSE_TRAIN = 0.05
PERIPHERAL_RATIO = 0.5
N_TRAIN = 300


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset_bundle(name, data_dir):
    xs, _ = load_features(name, data_dir)
    graphs = load_graphs_raw(name, data_dir)
    all_x = torch.cat(xs)
    mean = all_x.mean(0)
    std = all_x.std(0).clamp_min(1e-8)
    for graph, x in zip(graphs, xs):
        graph.x = (x - mean) / std
    return {"graphs": graphs}


RW_Parameters = {
    "NCI1": {"N_sampledgraphs": 300, "N_path": 8, "walk_len": 12, "N_restart": 2},
    "DD": {"N_sampledgraphs": 300, "N_path": 6, "walk_len": 10, "N_restart": 3},
    "COLLAB": {"N_sampledgraphs": 300, "N_path": 10, "walk_len": 16, "N_restart": 2},
}


def build_adjacency_list(edge_index: torch.Tensor, num_nodes: int):
    adj = [[] for _ in range(num_nodes)]
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    for u, v in zip(src, dst):
        adj[u].append(v)
    return adj


def random_walk_paths(edge_index: torch.Tensor, num_nodes: int, n_path: int, walk_len: int, n_restart: int):
    adj = build_adjacency_list(edge_index, num_nodes)
    visited = set()

    for _ in range(n_path):
        start = random.randrange(num_nodes)
        cur = start
        visited.add(cur)
        for _ in range(walk_len):
            nbrs = adj[cur]
            if len(nbrs) == 0:
                cur = random.randrange(num_nodes)
            else:
                cur = random.choice(nbrs)
            visited.add(cur)

            if n_restart > 0 and random.random() < (1.0 / (n_restart + 1)):
                cur = start
                visited.add(cur)

    return sorted(visited)


def induced_subgraph_from_nodes(graph: Data, node_ids):
    node_ids = torch.tensor(node_ids, dtype=torch.long)
    mapping = {int(n.item()): i for i, n in enumerate(node_ids)}

    src = graph.edge_index[0].tolist()
    dst = graph.edge_index[1].tolist()
    edges = []
    for u, v in zip(src, dst):
        if u in mapping and v in mapping:
            edges.append([mapping[u], mapping[v]])

    if len(edges) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_index = to_undirected(edge_index)

    x = graph.x[node_ids]
    return Data(x=x, edge_index=edge_index)


def sample_randomwalk_subgraphs(graphs, rw_cfg):
    sampled = []
    n_target = rw_cfg["N_sampledgraphs"]

    while len(sampled) < n_target:
        g = random.choice(graphs)
        nodes = random_walk_paths(
            edge_index=g.edge_index,
            num_nodes=g.num_nodes,
            n_path=rw_cfg["N_path"],
            walk_len=rw_cfg["walk_len"],
            n_restart=rw_cfg["N_restart"],
        )
        if len(nodes) < 2:
            continue
        sampled.append(induced_subgraph_from_nodes(g, nodes))

    return sampled


def attach_graphs_node0(base_graph: Data, attach_graphs: list[Data]):
    n = base_graph.num_nodes
    chunks, edges, bridges = [base_graph.x], [base_graph.edge_index], []
    for g in attach_graphs:
        u = random.randrange(n)
        bridges.extend([(u, n), (n, u)])
        edges.append(g.edge_index + n)
        chunks.append(g.x)
        n += g.num_nodes
    edges.append(torch.tensor(bridges, dtype=torch.long).T)
    mask = torch.arange(n) >= base_graph.num_nodes
    return Data(x=torch.cat(chunks), edge_index=torch.cat(edges, dim=1),
                y=torch.tensor([1], dtype=torch.long), mask_inject=mask.float())


class TokenAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.scale = dim ** 0.5

    def forward(self, context: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        q = self.q(context)
        k = self.k(tokens)
        return (q @ k.T) / self.scale


class Model_AD(nn.Module):
    def __init__(self, n_vq=128, dim=64, tau=0.5, N_vq_sampled=12):
        super().__init__()
        self.N_vq_sampled = N_vq_sampled
        self.tau = tau
        self.tokens = nn.Parameter(torch.randn(n_vq, dim) * 0.02)
        self.attention = TokenAttention(dim)
        self.fc = nn.Linear(1, 1)
        self.enc = nn.Linear(dim, dim)

    def fetch(self, context):
        if self.training:
            similarity = self.attention(context, self.tokens)
        else:
            similarity = F.normalize(context, dim=-1) @ F.normalize(self.tokens, dim=-1).T
        return self.tokens[similarity.topk(self.N_vq_sampled, dim=-1).indices]

    def node_weights(self, z, tokens):
        cos = F.normalize(z, dim=-1) @ F.normalize(tokens, dim=-1).T
        # To reduce randomness, use soft weights instead of Gumbel-Softmax during adaptation and inference.
        if not self.training:
            best = cos.amax(dim=-1)
            return torch.sigmoid(best / self.tau), best
        sim = (cos + 1.) / 2.
        pi = F.gumbel_softmax(sim / self.tau, tau=self.tau, hard=False, dim=-1)
        return pi.max(dim=-1).values, sim.max(dim=-1).values

    def forward(self, context, x, batch):
        z = self.enc(x)
        retrieved = self.fetch(context)
        distances, similarities, masks = [], [], []
        for i, tokens in enumerate(retrieved):
            nodes = z[batch == i]
            w, sim = self.node_weights(nodes, tokens)
            similarities.append(sim)
            masks.append(w)
            pooled = (nodes * w[:, None]).sum(0) / w.sum().clamp_min(1e-8)
            match = F.normalize(pooled[None], dim=-1) @ F.normalize(tokens, dim=-1).T
            distances.append(1. - match.max(dim=-1).values.squeeze(0))
        logits = self.fc(torch.stack(distances)[:, None]).squeeze(-1)
        return logits, torch.cat(similarities), torch.cat(masks)


def graph_embedding_mean(graphs):
    embs = []
    for g in graphs:
        embs.append(g.x.mean(dim=0))
    return torch.stack(embs, dim=0)


def build_augmented_batch(raw_graphs, subgraph_pool, peripheral_ratio):
    out_raw = []
    out_aug = []

    for g in raw_graphs:
        target_nodes = max(1, int(peripheral_ratio * g.num_nodes))
        attach_list = []
        acc_nodes = 0

        while acc_nodes < target_nodes:
            sg = random.choice(subgraph_pool)
            attach_list.append(sg)
            acc_nodes += sg.num_nodes

        aug_g = attach_graphs_node0(g, attach_list)
        out_raw.append(
            Data(
                x=g.x,
                edge_index=g.edge_index,
                y=torch.tensor([0], dtype=torch.long),
                mask_inject=torch.zeros(g.num_nodes, dtype=torch.float32),
            )
        )
        out_aug.append(aug_g)

    return out_raw, out_aug


def make_context_for_batch(graphs):
    return graph_embedding_mean(graphs)


def motif_pools(dataset_bundles):
    sampled_subgraphs = {
        ds: sample_randomwalk_subgraphs(dataset_bundles[ds]["graphs"], RW_Parameters[ds])
        for ds in TRAIN_DATASETS
    }
    return sampled_subgraphs


def donor_pools(sampled_subgraphs):
    return {ds: [g for other in TRAIN_DATASETS if other != ds for g in sampled_subgraphs[other]]
            for ds in TRAIN_DATASETS}


def train_model(dataset_bundles, sampled_subgraphs, device, epochs, lr):
    model = Model_AD().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    pools = donor_pools(sampled_subgraphs)
    model.train()
    for _ in range(epochs):
        for ds in TRAIN_DATASETS:

            graphs = dataset_bundles[ds]["graphs"]
            sampled = random.sample(graphs, k=min(N_TRAIN, len(graphs)))

            raw_graphs, aug_graphs = build_augmented_batch(
                raw_graphs=sampled,
                subgraph_pool=pools[ds],
                peripheral_ratio=PERIPHERAL_RATIO,
            )

            train_mix = raw_graphs + aug_graphs
            labels = torch.tensor([0] * len(raw_graphs) + [1] * len(aug_graphs), dtype=torch.float32, device=device)

            batch_obj = Batch.from_data_list(train_mix).to(device)
            context = make_context_for_batch(train_mix).to(device)

            logits, node_sim_max, node_mask_w = model(
                context=context,
                x=batch_obj.x,
                batch=batch_obj.batch,
            )

            cls_loss = loss_fn(logits, labels)

            eps = 1e-8
            sim = node_sim_max.clamp(min=eps, max=1.0 - eps)
            inject_mask = batch_obj.mask_inject.float()
            aug_graph_start = len(raw_graphs)
            aug_node_mask = (batch_obj.batch >= aug_graph_start).float()
            eff_mask = inject_mask * aug_node_mask
            mask_loss_num = (-(eff_mask * torch.log(1.0 - sim))).sum()
            mask_loss_den = eff_mask.sum().clamp(min=1.0)
            mask_loss = mask_loss_num / mask_loss_den

            sparse_loss_train = node_mask_w.sum() / node_mask_w.numel()

            loss = cls_loss + LAMBDA_MASK * mask_loss + LAMBDA_SPARSE_TRAIN * sparse_loss_train
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def main():
    config = json.loads((ROOT / "configs" / "pretrain.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--epochs", type=int, default=config["epochs"])
    parser.add_argument("--lr", type=float, default=config["lr"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    bundles = {d: load_dataset_bundle(d, args.data_dir) for d in TRAIN_DATASETS}
    set_seed(args.seed)
    pools = motif_pools(bundles)
    model = train_model(bundles, pools, args.device, args.epochs, args.lr)
    model_dir = args.model_dir or ROOT / "runs" / f"seed{args.seed}"
    save_model_pkl(model.cpu().state_dict(), model_dir / PRETRAIN)


if __name__ == "__main__":
    main()
