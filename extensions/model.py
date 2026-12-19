from functools import partial
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from backbone import (Model_Finetune, N_RW, spectral_energy, spectral_energy_normalization,
                      structure_normalization)
from Utils.setupGC import load_graphs_raw
from .adaptation import fit_profile_head
from .discrepancy import contrast_discrepancy
from .profiles import attribute_distance, joint_discrepancy, profile_normalization, walk_distances
from .sampling import paired_graphs


class GenGLADPlusPlus(Model_Finetune):
    def __init__(self, model_dir, dataset, data_dir):
        super().__init__(model_dir)
        self.raw = load_graphs_raw(dataset, data_dir)
        path = Path(__file__).resolve().parents[1] / "attributes" / f"{dataset}.npz"
        self.types = self.attributes = None
        if path.is_file():
            sizes = np.array([g.num_nodes for g in self.raw])
            with np.load(path, allow_pickle=False) as data:
                if any(len(data[key]) != sizes.sum() for key in data.files):
                    raise ValueError(f"Node count mismatch for {dataset}")
                offsets = np.cumsum(sizes)[:-1]
                self.types = np.split(data["types"], offsets)
                if "attr" in data:
                    self.attributes = np.split(data["attr"], offsets)

    @torch.no_grad()
    def backbone(self, graphs, state, support=None):
        real = torch.cat(graphs)
        mean, std = real.mean(0), real.std(0)
        sizes = list(map(len, graphs))
        x = structure_normalization(real, mean, std)
        energy = torch.stack([spectral_energy(g) for g in graphs])
        if support is not None:
            parts = x.split(sizes)
            state["context"] = torch.stack([parts[i].mean(0) for i in support]).mean(0)
            state["reference_energy"] = energy[support].reciprocal().mean().reciprocal()
        evidence = self.encode_batch(x, sizes, energy, state, support)
        return evidence, x.split(sizes), energy

    def encode_batch(self, x, sizes, energy, state, support=None):
        raw, hidden, tokens = self.pool(x, sizes, state["context"])
        if support is not None:
            state["anchors"] = hidden[support]
        evidence = self.discrepancy(raw, hidden, tokens, state["context"], state["anchors"],
                                    energy, state["reference_energy"])
        return evidence

    @staticmethod
    def expand(values, support, extra):
        if values is None:
            return None
        batch = values.copy()
        for g in extra:
            x = values[support[g.source]]
            batch.append(x[g.subset.numpy()] if "subset" in g else x)
        return batch

    @torch.no_grad()
    def evidence(self, graphs, state, support=None, extra=()):
        if support is not None:
            state["support"] = torch.tensor(support, dtype=torch.long)
        indices = state["support"].tolist()
        x = [g.x for g in extra]
        original, nodes, energy = self.backbone(graphs, state, support)
        if x:
            real = torch.cat(graphs)
            sizes = list(map(len, x))
            z = structure_normalization(torch.cat(x), real.mean(0), real.std(0))
            e = torch.stack([spectral_energy(g) for g in x])
            synthetic = self.encode_batch(z, sizes, e, state)
            original = np.vstack((original, synthetic))
            nodes = nodes + z.split(sizes)
            energy = torch.cat((energy, e))
        n = len(graphs)
        reference = state["reference_energy"]
        walk = torch.stack([g[:, 1:N_RW].mean(0) for g in nodes]).double()
        walk, _ = spectral_energy_normalization(walk, walk[indices].mean(0), energy, reference)
        features = np.column_stack((walk.numpy(), original[:, :3]))
        if support is not None:
            state["contrast_ref"] = torch.from_numpy(features[indices].mean(0))
        contrast = contrast_discrepancy(features, n, state["contrast_ref"].numpy(), walk.size(1))
        original = np.column_stack((original, contrast))

        raw = [*self.raw, *extra]
        types = self.expand(self.types, indices, extra)
        attributes = self.expand(self.attributes, indices, extra)
        normalize_profile = partial(profile_normalization, n=n, support=indices,
                                    energy=energy, reference_energy=reference)
        with threadpool_limits(limits=1, user_api="blas"):
            structural, volume = walk_distances(raw, nodes, [*graphs, *x], n, normalize_profile)
            attribute = attribute_distance(raw, types, attributes, n, normalize_profile)
            return joint_discrepancy(original, (structural, volume, attribute), indices)

    def adapt(self, graphs, support, raw_support, optimizer, lr, steps, seed, *, margin=0.):
        positives, negatives = paired_graphs(raw_support, seed)
        state = {}
        evidence = self.evidence(graphs, state, support, positives + negatives)
        train = np.concatenate((evidence[support], evidence[len(graphs):]))
        weight, scale, center = fit_profile_head(train, margin, optimizer, lr, steps)
        state.update(weight=torch.from_numpy(weight), scale=torch.from_numpy(scale),
                     center=torch.from_numpy(center))
        return state

    def forward(self, graphs, state):
        evidence = self.evidence(graphs, state)
        return self.score_discrepancy(evidence, state)
