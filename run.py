import argparse
import json
from pathlib import Path

import numpy as np
import torch

from backbone import Model_Finetune, N_ADAPT, evaluate, print_metrics
from Utils.setupGC import (DATA_DIR, MODEL_DIR, PRETRAIN, ROOT, TARGETS, load_features,
                           load_graphs_raw, load_model_pkl, save_model_pkl)

Method = "GenGLAD++"


def parse_args(mode):
    parser = argparse.ArgumentParser()
    if mode is None:
        parser.add_argument("mode", choices=("inference", "finetune"))
    else:
        parser.set_defaults(mode=mode)
    parser.add_argument("--Method", choices=("GenGLAD", "GenGLAD++"), default=Method)
    parser.add_argument("--dataset", choices=(*TARGETS, "all"), default="AIDS")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--pretrained-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    if mode != "inference":
        parser.add_argument("--optimizer", choices=("L-BFGS-B", "Adam"))
        parser.add_argument("--seed", type=int)
        parser.add_argument("--lr", type=float)
        parser.add_argument("--epochs", type=int)
        parser.add_argument("--margin", type=float)
    args = parser.parse_args()
    if args.mode == "inference":
        if any(getattr(args, key, None) is not None for key in ("optimizer", "seed", "lr", "epochs", "margin")):
            parser.error("Training options apply only to finetune.")
    elif args.margin is not None and args.Method != "GenGLAD++":
        parser.error("--margin requires --Method GenGLAD++.")
    return args


def hyperparameters(args, name):
    path = ROOT / "configs" / args.Method / f"{name}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    keys = {"seed", "optimizer", "lr", "epochs"}
    if args.Method == "GenGLAD++":
        keys.add("margin")
    if config.keys() != keys:
        raise ValueError(f"Expected {sorted(keys)} in {path}")
    for key in keys:
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config["steps"] = config.pop("epochs")
    return config


def run_dataset(args, name):
    if args.mode == "finetune":
        config = hyperparameters(args, name)
        model_dir = args.model_dir or ROOT / "runs" / f"seed{config['seed']}"
    else:
        model_dir = args.model_dir or MODEL_DIR
    pretrained_dir = args.pretrained_dir or (model_dir if (model_dir / PRETRAIN).is_file() else MODEL_DIR)
    path = model_dir / args.Method / f"{name}_Mixer.pkl"
    if args.Method == "GenGLAD++":
        from extensions.model import GenGLADPlusPlus
        model = GenGLADPlusPlus(pretrained_dir, name, args.data_dir)
    else:
        model = Model_Finetune(pretrained_dir)
    graphs, labels = load_features(name, args.data_dir, labels=True)
    if args.mode == "finetune":
        support = np.flatnonzero(labels == 0)[:N_ADAPT].tolist()
        if len(support) != N_ADAPT:
            raise ValueError(f"Expected {N_ADAPT} normal graphs")
        raw = load_graphs_raw(name, args.data_dir, support)
        state = model.adapt(graphs, support, raw, **config)
        save_model_pkl(state, path)
    else:
        state = load_model_pkl(path)
    print_metrics(name, evaluate(labels, model(graphs, state)))


def main(mode=None):
    args = parse_args(mode)
    torch.set_num_threads(3)
    for name in TARGETS if args.dataset == "all" else [args.dataset]:
        run_dataset(args, name)


if __name__ == "__main__":
    main()
