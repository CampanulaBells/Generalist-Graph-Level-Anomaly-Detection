import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model_pkls" / "seed0"
PRETRAIN = "GenGLAD_Pretrain.pkl"
SOURCES = ("NCI1", "DD", "COLLAB")
TARGETS = ("AIDS", "BZR", "COX2", "DHFR", "MUTAG", "PTC_MR", "ENZYMES",
           "PROTEINS", "IMDB-BINARY", "REDDIT-BINARY")


def load_features(name, data_dir=DATA_DIR, labels=False):
    with np.load(Path(data_dir) / f"{name}.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["x"])
        sizes = data["sizes"].tolist()
        y = data["y"].astype(int) if labels else None
    if x.ndim != 2 or x.shape[1] != 64 or len(x) != sum(sizes) or min(sizes) <= 0:
        raise ValueError(f"Invalid graph features for {name}")
    return x.split(sizes), y


def load_graphs_raw(name, data_dir=DATA_DIR, indices=None):
    with np.load(Path(data_dir) / f"{name}.npz", allow_pickle=False) as data:
        sizes = data["sizes"]
        edges = data["edge_index"]
        offsets = np.r_[0, np.cumsum(data["edge_sizes"])]
    if indices is None:
        indices = range(len(sizes))
    return [Data(edge_index=torch.from_numpy(edges[:, offsets[i]:offsets[i+1]].astype(np.int64)),
                 num_nodes=int(sizes[i])) for i in indices]


def save_model_pkl(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as fp:
        pickle.dump({k: v.detach().cpu().contiguous().clone() for k,v in state.items()},
                    fp, protocol=4)
    os.replace(temp, path)


def load_model_pkl(path):
    with Path(path).open("rb") as fp:
        return pickle.load(fp)
