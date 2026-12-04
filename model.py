import random
from types import MethodType

import numpy as np
import torch
from pygod.nn.decoder import DotProductDecoder
from pygod.nn.functional import double_recon_loss
from torch import nn
from torch_geometric.nn import GCN, GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_dense_adj

from structure import StructureTarget


class GraphAE(nn.Module):
    def __init__(self, feature_dim, hidden_dim, dropout):
        super().__init__()
        activation = nn.LeakyReLU(0.1)
        self.shared_encoder = GCN(feature_dim, hidden_dim, num_layers=2,
                                  out_channels=hidden_dim, dropout=dropout, act=activation)
        self.attr_decoder = GCN(hidden_dim, hidden_dim, num_layers=2,
                                out_channels=feature_dim, dropout=dropout, act=activation)
        self.struct_decoder = DotProductDecoder(hidden_dim, hidden_dim, num_layers=1,
                                                dropout=dropout, act=activation, sigmoid_s=False)

    def forward(self, x, edges):
        embedding = self.shared_encoder(x, edges)
        return self.attr_decoder(embedding, edges), self.struct_decoder(embedding, edges)


def use_sparse_gcn(model, x, edges):
    n = len(x)
    index, weight = gcn_norm(edges, None, n, False, True, "source_to_target", x.dtype)
    adjacency = torch.sparse_coo_tensor(index.flip(0), weight, (n, n)).coalesce().to_sparse_csr()

    def forward(layer, features, edge_index, edge_weight=None):
        transformed = torch.sparse.mm(adjacency, layer.lin(features))
        return transformed + layer.bias if layer.bias is not None else transformed

    for layer in model.modules():
        if isinstance(layer, GCNConv):
            layer.forward = MethodType(forward, layer)


def fit_and_score(x, edges, config, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = GraphAE(x.shape[1], config["width"], config["dropout"]).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)
    alpha = config["attribute_weight"]

    if config["backend"] == "gram":
        target = StructureTarget(edges, len(x))
        use_sparse_gcn(model, x, edges)

        def reconstruction():
            embedding = model.shared_encoder(x, edges)
            features = model.attr_decoder(embedding, edges)
            structure = model.struct_decoder.nn(embedding, edges)
            attr_error = torch.sum(torch.pow(x - features, 2), dim=1).sqrt()
            return alpha * attr_error + (1 - alpha) * target.error(structure)
    else:
        target = to_dense_adj(edges, max_num_nodes=len(x))[0]

        def reconstruction():
            features, structure = model(x, edges)
            return double_recon_loss(x, features, target, structure, alpha)

    best_loss, best_epoch, best_state = float("inf"), 0, None
    stale = 0
    for epoch in range(1, 301):
        model.train()
        optimizer.zero_grad()
        loss = reconstruction().mean()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        value = loss.item()
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 100:
                break

    if best_state is None:
        raise RuntimeError("No finite autoencoder checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scores = reconstruction()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite autoencoder scores")
    return scores, best_epoch


def smooth_scores(scores, edge_index, alpha):
    if alpha <= 0 or edge_index.numel() == 0:
        return scores
    source, target = edge_index
    values = scores[source]
    total = torch.zeros_like(scores).index_add_(0, target, values)
    degree = torch.zeros_like(scores).index_add_(0, target, torch.ones_like(values))
    return (1.0 - alpha) * scores + alpha * (total / degree.clamp_min(1.0))
