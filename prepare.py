import argparse
import csv
import io
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.sparse import csr_matrix, issparse

from data import GRAPHS, save_arrays, sha256, validate_graph, validate_labels, write_atomic


def asset(directory, source):
    path = directory / source["filename"]
    if not path.is_file():
        if "url" not in source:
            raise FileNotFoundError(f"{path}\n{source['source']}")

        def download(temp):
            with urlopen(source["url"], timeout=120) as response, temp.open("wb") as stream:
                shutil.copyfileobj(response, stream)

        write_atomic(path, download)
    if "sha256" in source and sha256(path) != source["sha256"]:
        raise ValueError(f"{path}: unexpected source SHA-256")
    return path


def read_pyg(path, dataset):
    import torch
    from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    with ZipFile(path) as archive:
        raw = archive.read(f"{dataset}.pt")
    with torch.serialization.safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        graph = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    return graph.x.numpy(), graph.edge_index.numpy(), graph.y.reshape(-1).ne(0).numpy()


def read_mat(path, care):
    if care:
        with ZipFile(path) as archive:
            name, = [n for n in archive.namelist() if Path(n).name.lower() == "amazon.mat"]
            contents = loadmat(io.BytesIO(archive.read(name)))
    else:
        contents = loadmat(path)
    fields = {k.lower(): v for k, v in contents.items()}
    features = fields["features" if care else "attributes"]
    graph = csr_matrix(fields["homo" if care else "network"])
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    labels = fields["label"]
    labels = (labels.toarray() if issparse(labels) else labels).reshape(-1).astype(np.int8)
    if care:
        labels[:3305] = -1
    return (features.toarray() if issparse(features) else features), np.stack(graph.nonzero()), labels


def read_tfinance(path):
    from dgl import load_graphs

    graphs, _ = load_graphs(str(path))
    graph = graphs[0]
    src, dst = graph.edges(order="eid")
    labels = graph.ndata["label"]
    if labels.ndim == 2:
        labels = labels.argmax(dim=1) if labels.shape[1] > 1 else labels.flatten()
    return graph.ndata["feature"].numpy(), np.stack((src.numpy(), dst.numpy())), labels.numpy()


def read_elliptic(directory, source):
    paths = [directory / f for f in source["filenames"]]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path}\n{source['source']}")
    features = np.loadtxt(paths[0], delimiter=",", dtype=np.float64)
    ids = {int(transaction): i for i, transaction in enumerate(features[:, 0])}
    with paths[1].open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        next(rows)
        edges = np.array([(ids[int(u)], ids[int(v)]) for u, v in rows], dtype=np.int64).T
    labels = np.full(len(features), -1, dtype=np.int8)
    mapping = {"unknown": -1, "1": 1, "2": 0}
    with paths[2].open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        next(rows)
        for tx, label in rows:
            labels[ids[int(tx)]] = mapping[label]
    return features[:, 1:], edges, labels


def prepare(dataset, source_dir, inputs, labels_dir):
    source = GRAPHS[dataset]["source"]
    kind = source["format"]
    if kind == "elliptic":
        x, edges, labels = read_elliptic(source_dir, source)
    else:
        path = asset(source_dir, source)
        if kind == "pyg":
            x, edges, labels = read_pyg(path, dataset)
        elif kind == "dgl":
            x, edges, labels = read_tfinance(path)
        else:
            x, edges, labels = read_mat(path, kind == "care")

    x = np.ascontiguousarray(x, dtype=np.float32)
    edges = np.ascontiguousarray(edges, dtype=np.int64)
    labels = np.ascontiguousarray(labels, dtype=np.int8)
    validate_graph(dataset, x, edges)
    validate_labels(dataset, labels)

    def save_labels(temp):
        with temp.open("wb") as stream:
            np.save(stream, labels, allow_pickle=False)
        if sha256(temp) != GRAPHS[dataset]["labels_sha256"]:
            raise ValueError(f"{dataset}: evaluation labels differ from the registered labels")

    write_atomic(labels_dir / f"{dataset}.npy", save_labels)
    save_arrays(inputs / f"{dataset}.npz", x=x, edge_index=edges)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=GRAPHS, default=list(GRAPHS))
    parser.add_argument("--source-dir", type=Path, default=Path("raw"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--labels", type=Path, default=Path("labels"))
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    for dataset in dict.fromkeys(args.datasets):
        if args.sources:
            source = GRAPHS[dataset]["source"]
            names = source.get("filenames") or [source["filename"]]
            print(dataset, *names, source.get("url") or source["source"], sep="\t")
        else:
            prepare(dataset, args.source_dir, args.inputs, args.labels)
            print(dataset, flush=True)


if __name__ == "__main__":
    main()
