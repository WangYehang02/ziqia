import torch


class StructureTarget:


    def __init__(self, edge_index, n_nodes):
        n_nodes = int(n_nodes)
        if n_nodes < 1:
            raise ValueError("Structure target needs at least one node")
        if (edge_index.dtype != torch.long or edge_index.ndim != 2 or
                edge_index.shape[0] != 2 or edge_index.layout != torch.strided):
            raise ValueError("Expected a strided long edge_index of shape (2,E)")
        if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= n_nodes):
            raise ValueError("Edge endpoint outside graph")
        values = torch.ones(edge_index.shape[1], dtype=torch.float64, device=edge_index.device)
        coo = torch.sparse_coo_tensor(edge_index, values, (n_nodes, n_nodes)).coalesce()


        if coo.values().numel() and float(coo.values().max()) > 2**24:
            raise ValueError("Parallel edge multiplicity exceeds exact float32 target range")
        self.adjacency = coo.to_sparse_csr()
        self.row_squared_norm = torch.zeros(n_nodes, dtype=torch.float64, device=edge_index.device)
        self.row_squared_norm.index_add_(0, coo.indices()[0], coo.values().square())
        self.n_nodes = n_nodes
        self._cpu_csr = None

    def _direct_rows(self, q, rows, row_block=16, col_block=8192):

        if self._cpu_csr is None:
            self._cpu_csr = (self.adjacency.crow_indices().cpu(),
                             self.adjacency.col_indices().cpu(),
                             self.adjacency.values().cpu())
        crow, columns, values = self._cpu_csr
        selected = rows.detach().cpu().tolist()
        chunks = []
        for start in range(0, len(selected), row_block):
            row_ids = selected[start:start + row_block]
            selected_q = q[row_ids]
            total = torch.zeros(len(row_ids), dtype=q.dtype, device=q.device)
            for left in range(0, self.n_nodes, col_block):
                right = min(self.n_nodes, left + col_block)
                target = torch.zeros((len(row_ids), right - left), dtype=q.dtype, device=q.device)
                for local_row, source_row in enumerate(row_ids):
                    lo, hi = int(crow[source_row]), int(crow[source_row + 1])
                    row_columns = columns[lo:hi]
                    mask = (row_columns >= left) & (row_columns < right)
                    target[local_row, (row_columns[mask] - left).to(q.device)] = values[lo:hi][mask].to(q.device)
                residual = target - selected_q @ q[left:right].t()
                total = total + residual.square().sum(dim=1)
            chunks.append(total)
        return torch.cat(chunks)

    def squared_error(self, q):
        if (q.ndim != 2 or q.shape[0] != self.n_nodes or q.shape[1] < 1 or
                q.device != self.adjacency.device or q.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Q must be float32/64 N-by-D on the target device")
        q64 = q.to(torch.float64)
        gram = q64.t() @ q64
        quadratic = ((q64 @ gram) * q64).sum(dim=1)
        aq = torch.sparse.mm(self.adjacency, q64)
        cross = (q64 * aq).sum(dim=1)
        squared = self.row_squared_norm + quadratic - 2 * cross
        scale = self.row_squared_norm + quadratic.abs() + 2 * cross.abs()
        tolerance = 256 * torch.finfo(torch.float64).eps * scale
        if bool((squared < -tolerance).any()):
            raise FloatingPointError("Structure Gram residual is substantially negative")

        repair = torch.nonzero((squared.abs() <= tolerance) & (scale > 0), as_tuple=False).flatten()
        if repair.numel():
            squared = squared.index_copy(0, repair, self._direct_rows(q64, repair))
        return squared

    def error(self, q):
        return self.squared_error(q).sqrt().to(q.dtype)
