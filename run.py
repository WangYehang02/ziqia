import argparse
from pathlib import Path

import numpy as np

from data import GRAPHS, SEEDS, load_graph, save_arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=GRAPHS, default=list(GRAPHS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--output", type=Path, default=Path("scores"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if not args.check_only:
        import torch
        from geometry import prepare_geometry, score_arrays
        from model import fit_and_score, smooth_scores

        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use a CUDA-enabled PyTorch build or --device cpu.")
        torch.set_num_threads(1)

    for dataset in dict.fromkeys(args.datasets):
        x, edges = load_graph(dataset, args.inputs)
        if args.check_only:
            print(dataset, flush=True)
            continue
        registration = GRAPHS[dataset]
        config = registration["model"]
        geometry = prepare_geometry(x, edges)
        x_tensor = torch.as_tensor(x, device=device)
        edge_tensor = torch.as_tensor(edges, device=device)
        for seed in dict.fromkeys(args.seeds):
            errors, epoch = fit_and_score(x_tensor, edge_tensor, config, seed)
            raw = smooth_scores(errors, edge_tensor, config["smoothing"])
            arrays = score_arrays(raw.cpu().numpy(), errors.cpu().numpy(), geometry)
            save_arrays(args.output / f"{dataset}_s{seed}.npz", **arrays, dataset=dataset,
                        seed=seed, epoch=epoch, input_sha256=registration["input_sha256"])
            print(f"{dataset} {seed} {epoch}", flush=True)
        del x, edges, x_tensor, edge_tensor, geometry, errors, raw, arrays


if __name__ == "__main__":
    main()
