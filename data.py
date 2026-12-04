import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

REGISTRY = json.loads(Path(__file__).with_name("datasets.json").read_bytes())
GRAPHS = REGISTRY["graphs"]
SEEDS = REGISTRY["seeds"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_graph(dataset, x, edge_index):
    graph = GRAPHS[dataset]
    for name, array in (("x", x), ("edge_index", edge_index)):
        array = np.ascontiguousarray(array)
        expected = graph["arrays"][name]
        if (list(array.shape) != expected["shape"] or str(array.dtype) != expected["dtype"]
                or hashlib.sha256(memoryview(array).cast("B")).hexdigest() != expected["sha256"]):
            raise ValueError(f"{dataset}: {name} does not match the registered graph")


def load_graph(dataset, directory):
    with np.load(directory / f"{dataset}.npz", allow_pickle=False) as data:
        if set(data.files) != {"x", "edge_index"}:
            raise ValueError(f"{dataset}: expected only x and edge_index")
        x, edge_index = data["x"], data["edge_index"]
    validate_graph(dataset, x, edge_index)
    return x, edge_index


def validate_labels(dataset, labels):
    graph = GRAPHS[dataset]
    if (labels.dtype != np.int8 or labels.shape != (graph["nodes"],)
            or not np.isin(labels, (-1, 0, 1)).all()
            or np.count_nonzero(labels >= 0) != graph["eligible"]
            or np.count_nonzero(labels == 1) != graph["positives"]):
        raise ValueError(f"{dataset}: invalid evaluation labels")


def load_labels(dataset, directory):
    path = directory / f"{dataset}.npy"
    if sha256(path) != GRAPHS[dataset]["labels_sha256"]:
        raise ValueError(f"{dataset}: labels do not match the registered node order and population")
    labels = np.load(path, allow_pickle=False)
    validate_labels(dataset, labels)
    return labels


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_arrays(path, **arrays):
    def save(temp):
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    write_atomic(path, save)
