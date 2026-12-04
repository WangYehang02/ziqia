from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.random_projection import SparseRandomProjection


def midrank(scores):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("Polarity inputs must be finite")
    if scores.size < 2:
        return np.full(scores.shape, 0.5)
    return (rankdata(scores, method="average") - 1) / (scores.size - 1)


def graph_reference(features, edge_index):

    x = np.asarray(features)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("Expected a nonempty node-by-feature matrix")
    n, width = x.shape
    dims = min(width, 96)
    projection = None
    if width > dims:
        projector = SparseRandomProjection(n_components=dims, random_state=431)
        projection = projector.fit(np.zeros((1, width), dtype=np.float32)).components_.tocsr()
    z = np.zeros((n, dims), dtype=np.float32)
    energy = np.zeros(n, dtype=np.float64)
    lengths_squared = np.zeros(n, dtype=np.float64)
    total_variance = 0.
    active = 0

    for start in range(0, width, 96):
        stop = min(start + 96, width)
        block = x[:, start:stop].astype(np.float64, copy=True)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite node attribute")
        varying = np.max(block, axis=0) != np.min(block, axis=0)
        active += int(varying.sum())
        original = block[:, varying]
        lengths_squared += np.einsum("ij,ij->i", original, original)
        total_variance += np.var(original, axis=0).sum()
        block -= np.median(block, axis=0)
        scale = np.sqrt(np.mean(block * block, axis=0))
        block /= np.where(scale > 0, scale, 1)
        np.arcsinh(block, out=block)
        block[:, ~varying] = 0
        energy += np.einsum("ij,ij->i", block, block)
        if projection is None:
            z[:, start:stop] = block
        else:
            z += (projection[:, start:stop] @ block.astype(np.float32).T).T
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z /= np.where(norms > 0, norms, 1)
    src, dst = np.asarray(edge_index)
    real = src != dst
    adj = csr_matrix((np.ones(np.count_nonzero(real), np.float32), (dst[real], src[real])), shape=(n, n))
    adj.data.fill(1)
    degree = np.diff(adj.indptr)
    has_neighbors = degree > 0
    context = (adj @ z) / np.maximum(1, degree[:, None]).astype(np.float32)
    observed = np.einsum("ij,ij->i", z, context, dtype=np.float64)
    expected = np.zeros(n)
    comparable = np.zeros(n, dtype=bool)
    bins = np.floor(np.log2(np.maximum(1, degree))).astype(int)
    for group in np.unique(bins[has_neighbors]):
        ix = np.flatnonzero(has_neighbors & (bins == group))
        if len(ix) < 2:
            continue

        mean_other = (context[ix].sum(axis=0, dtype=np.float64) - context[ix]) / (len(ix) - 1)
        expected[ix] = np.einsum("ij,ij->i", z[ix], mean_other)
        comparable[ix] = True
    advantage = observed - expected
    h = (max(0., float(np.sign(advantage[comparable]).mean())) if comparable.any() else 0.)
    ctx_rank = np.full(n, .5)
    ctx_rank[comparable] = midrank(-advantage[comparable])
    rarity = midrank(energy)
    weight = h * comparable * degree / (degree + 1.)
    anchor = midrank((1 - weight) * rarity + weight * ctx_rank)
    radial_share = float(np.clip(np.var(np.sqrt(lengths_squared)) / total_variance, 0, 1)) if total_variance else 1.
    return anchor, {"radial_share": radial_share, "n_comparable": int(comparable.sum()),
                    "graph_predictability": h, "mean_context_weight": float(weight.mean()),
                    "comparable_fraction": float(comparable.mean()), "varying_features": active}


def _units(x):
    norm = np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64))
    return x / np.where(norm > 0, norm, 1.).astype(np.float32)[:, None]


def _angular_gap(x, edge_index, degree):
    n, width = x.shape
    if n <= 1:
        return np.zeros(n)
    z = _units(np.asarray(x, dtype=np.float32))
    dim = min(64, width-1, n-1)
    if dim > 0 and np.any(z):
        z = _units(TruncatedSVD(n_components=dim, n_iter=7, random_state=1729).fit_transform(csr_matrix(z)))
    src, dst = edge_index
    valid_edges = src != dst
    src, dst = src[valid_edges], dst[valid_edges]
    affinity = np.zeros(n, dtype=np.float64)
    for start in range(0, len(src), 8192):
        ix = slice(start, start + 8192)
        cos = np.einsum("ij,ij->i", z[src[ix]], z[dst[ix]])
        np.add.at(affinity, dst[ix], np.clip(cos, -1, 1))
    k = min(10, n-1)
    top = np.empty(n, dtype=np.float64)
    batch = max(1, min(512, 8_000_000 // n))
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        sim = np.clip(z[start:stop] @ z.T, -1, 1)
        sim[np.arange(stop-start), np.arange(start, stop)] = -np.inf
        sim.partition(n-k, axis=1)
        top[start:stop] = sim[:, -k:].mean(axis=1)
    valid = degree > 0
    gap = top - affinity / np.maximum(1, degree)
    gap[~valid] = np.median(gap[valid]) if valid.any() else 0.
    return gap


def _magnitude_prior(x, edge_index):

    x = torch.as_tensor(x, dtype=torch.float32, device="cpu")
    edges = torch.as_tensor(edge_index, dtype=torch.long, device="cpu")
    total = torch.zeros_like(x)
    batch = max(1, min(4096, 1_000_000 // max(1, x.shape[1])))
    for src, dst in edges.split(batch, dim=1):
        total.index_add_(0, dst, x[src])
    degree = torch.bincount(edges[1], minlength=len(x)).float().clamp_min(1)
    return torch.linalg.vector_norm(x - total / degree[:, None], dim=1).numpy()


@dataclass
class GeometryState:
    reference: np.ndarray
    degree_rank: np.ndarray
    diagnostics: dict
    feature_anchor: np.ndarray


def prepare_geometry(x, edge_index):

    x, e = np.asarray(x), np.asarray(edge_index)
    if x.ndim != 2 or not len(x) or e.ndim != 2 or e.shape[0] != 2 or e.dtype.kind not in "iu":
        raise ValueError("Expected features and an integer edge index of shape (2,E)")
    if e.size and (e.min() < 0 or e.max() >= len(x)):
        raise ValueError("Edge outside of feature matrix")
    degree = np.bincount(e[1, e[0] != e[1]], minlength=len(x))
    feature_anchor, info = graph_reference(x, e)
    cutoff = 2 / np.sqrt(max(1, info["n_comparable"]))
    angular = info["radial_share"] < .5 and info["graph_predictability"] > cutoff
    if angular:
        probe = _angular_gap(x, e, degree)
    else:
        probe = _magnitude_prior(x, e)
    probe = midrank(probe)
    if len(probe) != len(x):
        raise ValueError("Graph probe has an unexpected node count")
    return GeometryState(probe, midrank(degree),
                         {**info, "reference_type": "angular" if angular else "magnitude",
                          "predictability_cutoff": float(cutoff)}, feature_anchor)


def _corr(a, b):
    ac, bc = a-a.mean(), b-b.mean()
    norm = np.linalg.norm(ac) * np.linalg.norm(bc)
    return float(np.clip(ac @ bc / norm,-1,1)) if norm else 0.


def orient(raw, rank, rho, angular):
    if angular:
        return midrank(-np.asarray(raw, dtype=np.float64)) if rho <= -0.1 else rank
    return 1 - rank if rho < np.sqrt(0.5) else rank


def polarity_score(raw, state, *, remove_polarity=False, remove_reference=False,
                   remove_anchor=False, legacy_degree=False):
    rank, reference = midrank(raw), state.reference
    if rank.shape != reference.shape:
        raise ValueError("Reconstruction and reference scores must have the same shape")
    if np.ptp(rank) == 0 or np.ptp(reference) == 0:
        return reference if np.ptp(rank) == 0 and not remove_reference else rank

    rho = _corr(rank, reference)
    info = state.diagnostics
    angular = info["reference_type"] == "angular"
    oriented = rank if remove_polarity else orient(raw, rank, rho, angular)
    if angular:
        return oriented if remove_reference else 0.5 * oriented + 0.5 * reference

    reference_weight = 0.0 if remove_reference else 0.05
    if legacy_degree:
        degree_rho = _corr(oriented, state.degree_rank)
        weight = degree_rho**2
        degree_score = 1 - state.degree_rank if degree_rho < 0 else state.degree_rank
        score = (oriented + 0.05 * reference + weight * degree_score) / (1.05 + weight)
    else:
        score = (oriented + reference_weight * reference) / (1 + reference_weight)
    if not remove_anchor and info["graph_predictability"] > info["predictability_cutoff"]:
        feature_weight = max(0.0, 2 * info["radial_share"] - 1) * (1 - abs(rho))**2
        if feature_weight > 0:
            score = (1 - feature_weight) * midrank(score) + feature_weight * state.feature_anchor
    return score


def score_arrays(raw, errors, geometry):
    rank = midrank(raw)
    reference = geometry.reference
    angular = geometry.diagnostics["reference_type"] == "angular"
    if np.ptp(rank) and np.ptp(reference):
        rho = _corr(rank, reference)
        oriented = orient(raw, rank, rho, angular)
        sign_oriented = 1 - rank if rho < 0 else rank
    else:
        oriented = sign_oriented = rank
    return {
        "full": polarity_score(raw, geometry),
        "no_polarity": polarity_score(raw, geometry, remove_polarity=True),
        "no_reference_fusion": polarity_score(raw, geometry, remove_reference=True),
        "anchor_same_head": polarity_score(geometry.feature_anchor, geometry),
        "no_smoothing": polarity_score(errors, geometry),
        "no_anchor_refinement": polarity_score(raw, geometry, remove_anchor=True),
        "legacy_degree": polarity_score(raw, geometry, legacy_degree=True),
        "raw_ae": raw,
        "oriented_ae": oriented,
        "reference": reference,
        "correlation_sign": sign_oriented,
        "sign_equal_blend": (sign_oriented + reference) / 2,
        "empirical_equal_blend": (oriented + reference) / 2,
    }
