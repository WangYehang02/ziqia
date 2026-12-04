import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from data import GRAPHS, SEEDS, load_labels, write_atomic

ARMS = (
    "full", "no_polarity", "no_reference_fusion", "anchor_same_head",
    "no_smoothing", "no_anchor_refinement", "legacy_degree", "raw_ae", "oriented_ae",
    "reference", "correlation_sign", "sign_equal_blend", "empirical_equal_blend",
)


def evaluate(datasets, seeds, scores_dir, labels_dir):
    auroc = np.empty((len(datasets), len(seeds), len(ARMS)))
    for i, dataset in enumerate(datasets):
        labels = load_labels(dataset, labels_dir)
        eligible = labels >= 0
        truth = labels[eligible]
        registration = GRAPHS[dataset]
        for j, seed in enumerate(seeds):
            path = scores_dir / f"{dataset}_s{seed}.npz"
            with np.load(path, allow_pickle=False) as data:
                identity = (data["dataset"].item(), data["seed"].item(), data["input_sha256"].item())
                if identity != (dataset, seed, registration["input_sha256"]):
                    raise ValueError(f"{path}: inconsistent score metadata")
                for k, arm in enumerate(ARMS):
                    scores = data[arm]
                    if scores.shape != labels.shape or not np.isfinite(scores).all():
                        raise ValueError(f"{path}: invalid score vector {arm}")
                    auroc[i, j, k] = 100 * roc_auc_score(truth, scores[eligible])

    graph_means = auroc.mean(axis=1)
    seed_macros = auroc.mean(axis=0)
    differences = graph_means[:, [0]] - graph_means
    bootstrap = np.random.default_rng(20261130).integers(len(datasets), size=(20_000, len(datasets)))
    intervals = np.quantile(differences[bootstrap].mean(axis=1), [0.025, 0.975], axis=0)
    return {
        "seeds": seeds,
        "per_graph": {
            dataset: {arm: dict(mean=float(graph_means[i, k]),
                                sd=float(auroc[i, :, k].std(ddof=1)) if len(seeds) > 1 else None)
                      for k, arm in enumerate(ARMS)}
            for i, dataset in enumerate(datasets)
        },
        "macro": {
            arm: dict(mean=float(seed_macros[:, k].mean()),
                      sd=float(seed_macros[:, k].std(ddof=1)) if len(seeds) > 1 else None,
                      full_minus=float(differences[:, k].mean()),
                      graph_bootstrap_ci95=intervals[:, k].tolist(),
                      wins_ties_losses=[int(np.count_nonzero(relation)) for relation in (
                          differences[:, k] > 0, differences[:, k] == 0, differences[:, k] < 0)])
            for k, arm in enumerate(ARMS)
        },
        "per_seed": {
            dataset: {seed: dict(zip(ARMS, auroc[i, j].tolist())) for j, seed in enumerate(seeds)}
            for i, dataset in enumerate(datasets)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=GRAPHS, default=list(GRAPHS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--scores", type=Path, default=Path("scores"))
    parser.add_argument("--labels", type=Path, default=Path("labels"))
    parser.add_argument("--output", type=Path, default=Path("auroc.json"))
    args = parser.parse_args()
    results = evaluate(list(dict.fromkeys(args.datasets)), list(dict.fromkeys(args.seeds)),
                       args.scores, args.labels)
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    write_atomic(args.output, lambda path: path.write_text(text, encoding="utf8"))
    print(json.dumps(results["macro"], indent=2))


if __name__ == "__main__":
    main()
