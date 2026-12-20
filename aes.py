"""
AES: Adaptive Exact Scoring on Subgraphs for Targeted Poisoning Attacks
on Node Classification.
"""

import argparse
import gc
import json
import os
import time

import numpy as np

# Compatibility aliases for DeepRobust on NumPy >= 1.24
for _alias, _target in [('int', int), ('float', float), ('bool', bool)]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)

import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.model_selection import train_test_split
from deeprobust.graph.data import Dataset
from deeprobust.graph.defense import GCN


# ---------------------------------------------------------------------------
# Default hyperparameters (consistent with the paper)
# ---------------------------------------------------------------------------
DEFAULT_DATASETS = ['cora', 'citeseer', 'polblogs', 'cora_ml', 'actor']
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
N_TARGETS = 40
N_REPEAT = 10
SGC_K = 2
DEFAULT_K_HOP = 2
DEFAULT_BETA = 0.3
SGC_EPSILON = 5.0
SURROGATE_LR = 0.01
SURROGATE_ITERS = 200

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------
def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_batch_size(n_desired, sub_size, feat_dim,
                    safety_fraction=0.5, memory_multiplier=5.0):
    """Estimate a GPU-safe batch size for batched subgraph forward passes."""
    if not torch.cuda.is_available():
        return n_desired
    free_mem, _ = torch.cuda.mem_get_info()
    bytes_per_item = (
        memory_multiplier * sub_size * sub_size * 4
        + 2 * sub_size * feat_dim * 4
    )
    max_affordable = int((free_mem * safety_fraction) / max(bytes_per_item, 1))
    return max(1, min(n_desired, max_affordable))


def compute_margin_gt(logits, target, label):
    """Classification margin: p[y_t] - max_{c != y_t} p[c]."""
    probs = torch.softmax(logits, dim=1)[target]
    correct = probs[label]
    others = torch.cat([probs[:label], probs[label + 1:]])
    return float((correct - others.max()).cpu())


def compute_margin_top1_top2(output, target):
    probs = torch.softmax(output, dim=1)[target].cpu().numpy()
    sorted_p = np.sort(probs)
    return float(sorted_p[-1] - sorted_p[-2])


def compute_dac(adj_before, adj_after):
    """Degree Assortativity Change (DAC) between original and perturbed graphs."""
    def assortativity(adj):
        if sp.issparse(adj):
            adj = adj.toarray()
        degrees = adj.sum(1)
        rows, cols = np.nonzero(np.triu(adj, k=1))
        if len(rows) < 2:
            return 0.0
        d_i, d_j = degrees[rows], degrees[cols]
        if np.std(d_i) < 1e-8 or np.std(d_j) < 1e-8:
            return 0.0
        r = np.corrcoef(d_i, d_j)[0, 1]
        return float(r) if not np.isnan(r) else 0.0

    return abs(assortativity(adj_after) - assortativity(adj_before))


# ---------------------------------------------------------------------------
# Dataset loading & experimental protocol
# ---------------------------------------------------------------------------
def _pyg_to_deeprobust_format(data):
    """Convert a PyTorch Geometric Data object to (adj, features, labels)."""
    num_nodes = data.num_nodes
    edge_index = data.edge_index.numpy()
    adj = sp.coo_matrix(
        (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
        shape=(num_nodes, num_nodes),
    ).tocsr()
    # Symmetrize and remove self-loops
    adj = adj + adj.T
    adj.data[:] = 1.0
    adj.setdiag(0)
    adj.eliminate_zeros()

    features = sp.csr_matrix(data.x.numpy().astype(np.float32))
    labels = data.y.numpy().astype(np.int64)
    return adj, features, labels


def load_actor(data_root='./data', max_retries=8, retry_delay_sec=3):
    """Load the Actor dataset via PyTorch Geometric."""
    from torch_geometric.datasets import Actor

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            dataset = Actor(root=os.path.join(data_root, 'actor'))
            return _pyg_to_deeprobust_format(dataset[0])
        except Exception as err:
            last_err = err
            if attempt < max_retries:
                time.sleep(retry_delay_sec)
    raise RuntimeError(f'Failed to load Actor dataset: {last_err}')


def load_dataset(dataset_name, data_root='./data'):
    if dataset_name in ('cora', 'citeseer', 'cora_ml'):
        data = Dataset(root=data_root, name=dataset_name, setting='gcn')
        return data.adj, data.features, data.labels
    if dataset_name == 'polblogs':
        data = Dataset(root=data_root, name='polblogs', setting='nettack')
        return data.adj, data.features, data.labels
    if dataset_name == 'actor':
        return load_actor(data_root=data_root)
    raise ValueError(f'Unsupported dataset: {dataset_name}')


def create_split(labels, seed):
    """Stratified 10% train / 10% val / 80% test split."""
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else labels
    idx_all = np.arange(len(labels_np))
    idx_labeled, idx_test = train_test_split(
        idx_all, test_size=0.80, stratify=labels_np, random_state=seed
    )
    idx_train, idx_val = train_test_split(
        idx_labeled, test_size=0.50,
        stratify=labels_np[idx_labeled], random_state=seed
    )
    return idx_train, idx_val, idx_test


def select_targets(adj, features, labels, idx_test, clean_model):
    """Select 40 correctly classified test nodes: 10 lowest-margin, 10 highest-margin, 20 random."""
    clean_model.eval()
    with torch.no_grad():
        output = clean_model.predict(features, adj)
    pred = torch.softmax(output, dim=1).argmax(1).cpu().numpy()
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else labels

    margin_list = [
        (int(i), compute_margin_top1_top2(output, int(i)))
        for i in idx_test if pred[i] == labels_np[i]
    ]
    margin_sorted = sorted(margin_list, key=lambda x: x[1])
    if len(margin_sorted) < N_TARGETS:
        raise RuntimeError(f'Insufficient correctly classified nodes: {len(margin_sorted)}')

    low = [x[0] for x in margin_sorted[:10]]
    high = [x[0] for x in margin_sorted[-10:]]
    middle = [x[0] for x in margin_sorted[10:-10]]
    rand = np.random.choice(middle, size=20, replace=False).tolist()
    return np.array(low + high + rand)


def train_clean_victim(adj, features, labels, idx_train, idx_val):
    model = GCN(
        nfeat=features.shape[1],
        nclass=int(labels.max()) + 1,
        nhid=16,
        dropout=0.5,
        with_relu=True,
        with_bias=True,
        device=device,
    ).to(device)
    model.fit(features, adj, labels, idx_train, idx_val, verbose=False)
    return model


# ---------------------------------------------------------------------------
# SGC surrogate & local subgraph propagation
# ---------------------------------------------------------------------------
def compute_norm_adj(adj):
    if sp.issparse(adj):
        adj = adj.toarray()
    adj = adj.astype(np.float32)
    A_tilde = adj + np.eye(adj.shape[0], dtype=np.float32)
    deg = A_tilde.sum(1)
    d = np.power(deg, -0.5)
    d[np.isinf(d)] = 0.0
    return (d[:, None] * A_tilde) * d[None, :]


def precompute_S(adj_norm, features, k):
    feat = (
        features.toarray().astype(np.float32)
        if sp.issparse(features)
        else np.array(features, dtype=np.float32)
    )
    S = feat.copy()
    for _ in range(k):
        S = adj_norm @ S
    return S.astype(np.float32)


class SGCSurrogate(nn.Module):
    def __init__(self, n_feat, n_class):
        super().__init__()
        self.W = nn.Linear(n_feat, n_class, bias=False)

    def forward(self, S):
        return self.W(S)

    def predict_proba(self, S):
        return torch.softmax(self.forward(S), dim=1)


def train_sgc_surrogate(adj, features, labels_np, idx_train):
    adj_norm = compute_norm_adj(adj)
    S_np = precompute_S(adj_norm, features, SGC_K)
    S = torch.FloatTensor(S_np).to(device)
    labels_t = torch.LongTensor(labels_np).to(device)
    n_class = int(labels_np.max()) + 1

    model = SGCSurrogate(S.shape[1], n_class).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=SURROGATE_LR, weight_decay=5e-4)
    model.train()
    for _ in range(SURROGATE_ITERS):
        opt.zero_grad()
        F.cross_entropy(model(S)[idx_train], labels_t[idx_train]).backward()
        opt.step()
    model.eval()
    return model, S


def bfs_khop(adj_csr, target, k, overrides=None):
    def get_neighbors(u):
        neighbors = set(adj_csr.getrow(u).indices.tolist())
        if not overrides:
            return neighbors
        if u == target:
            for v, val in overrides.items():
                if val == 1:
                    neighbors.add(v)
                else:
                    neighbors.discard(v)
        elif u in overrides:
            if overrides[u] == 1:
                neighbors.add(target)
            else:
                neighbors.discard(target)
        return neighbors

    visited, frontier = {target}, {target}
    for _ in range(k):
        nxt = set()
        for u in frontier:
            nxt |= get_neighbors(u) - visited
        visited |= nxt
        frontier = nxt
    return visited


def extract_local_dense(adj_csr, target, overrides, node_list):
    sub = adj_csr[np.ix_(node_list, node_list)].toarray().astype(np.float32)
    if overrides and target in node_list:
        idx_map = {n: i for i, n in enumerate(node_list)}
        t_local = idx_map[target]
        for v, val in overrides.items():
            if v in idx_map:
                v_local = idx_map[v]
                sub[t_local, v_local] = val
                sub[v_local, t_local] = val
    return sub


def extract_local_rect(adj_csr, target, overrides, rows, cols):
    sub = adj_csr[np.ix_(rows, cols)].toarray().astype(np.float32)
    if overrides:
        if target in rows:
            t_local = rows.index(target)
            col_idx = {n: i for i, n in enumerate(cols)}
            for v, val in overrides.items():
                if v in col_idx:
                    sub[t_local, col_idx[v]] = val
        if target in cols:
            t_local = cols.index(target)
            row_idx = {n: i for i, n in enumerate(rows)}
            for v, val in overrides.items():
                if v in row_idx:
                    sub[row_idx[v], t_local] = val
    return sub


def true_degree_np(orig_deg_full, target, orig_neighbors, overrides, node_list):
    """Compute full-graph node degrees updated with current edge overrides."""
    deg = orig_deg_full[node_list].astype(np.float32).copy()
    if overrides:
        idx_map = {v: i for i, v in enumerate(node_list)}
        delta_target = 0.0
        for v, val in overrides.items():
            d = val - (1.0 if v in orig_neighbors else 0.0)
            delta_target += d
            if v in idx_map:
                deg[idx_map[v]] += d
        if target in idx_map:
            deg[idx_map[target]] += delta_target
    return deg


def missing_neighbor_agg(adj_csr, orig_deg_full, feat_np, exclude_nodes):
    """Precompute aggregated 1-hop contributions from neighbors outside `exclude_nodes`."""
    N = adj_csr.shape[0]
    keep_mask = np.ones(N, dtype=np.float32)
    if len(exclude_nodes) > 0:
        keep_mask[np.array(sorted(exclude_nodes), dtype=np.int64)] = 0.0
    deg_inv_sqrt = 1.0 / np.sqrt(orig_deg_full + 1.0)
    weighted_feat = feat_np * deg_inv_sqrt[:, None] * keep_mask[:, None]
    return np.asarray(adj_csr @ weighted_feat, dtype=np.float32)


def sgc_subgraph_forward(A_sub_t, X_sub, W_matrix, k, epsilon, true_deg_t):
    n = A_sub_t.shape[0]
    A_tilde = A_sub_t + torch.eye(n, device=A_sub_t.device)
    deg = true_deg_t + 1.0
    d = deg.pow(-0.5)
    d[torch.isinf(d)] = 0.0
    A_hat = d.unsqueeze(1) * A_tilde * d.unsqueeze(0)
    S = X_sub
    for _ in range(k):
        S = A_hat @ S
    return (S @ W_matrix) / epsilon


def sgc_subgraph_forward_batched(A_batch, X_batch, W_matrix, k, epsilon,
                                 true_deg_batch_t, boundary_correction=None):
    """Batched K-hop SGC propagation on local subgraphs with optional boundary compensation."""
    B, n, _ = A_batch.shape
    eye = torch.eye(n, device=A_batch.device).unsqueeze(0)
    A_tilde = A_batch + eye
    deg = true_deg_batch_t + 1.0
    d = deg.pow(-0.5)
    d[torch.isinf(d)] = 0.0
    A_hat = d.unsqueeze(-1) * A_tilde * d.unsqueeze(-2)

    S = X_batch
    if S.dim() == 2:
        S = S.unsqueeze(0).expand(B, -1, -1)
    for hop in range(k):
        S = torch.bmm(A_hat, S)
        if boundary_correction is not None and hop == 0:
            S = S + boundary_correction
    return torch.matmul(S, W_matrix) / epsilon


# ---------------------------------------------------------------------------
# AES core algorithm
# ---------------------------------------------------------------------------
def select_potential_nodes(adj_csr, overrides, feat_np, labels_np, target,
                           ct, ct_prime, Vs, budget, W_matrix,
                           orig_deg_full, orig_neighbors,
                           beta=DEFAULT_BETA, ablation_no_exact=False):
    """
    Coarse-to-fine candidate selection:
      1. Gradient coarse screening on Vs U Vp.
      2. Adaptive candidate sizing: n_exact = min(P, max(B, ceil(beta * sqrt(P * B)))).
      3. Batched exact scoring with true-degree normalization & boundary compensation.
    """
    Vp_cands = [u for u in np.where(labels_np == ct_prime)[0] if u not in Vs]
    if len(Vp_cands) == 0:
        return []
    if len(Vp_cands) <= budget:
        return Vp_cands

    S = len(Vs)
    B = budget
    P = len(Vp_cands)

    # Stage 1: Gradient coarse screening
    V_tmp = sorted(set(Vs) | set(Vp_cands))
    node2idx = {v: i for i, v in enumerate(V_tmp)}
    t_idx = node2idx[target]

    A_tmp_np = extract_local_dense(adj_csr, target, overrides, V_tmp)
    A_tmp_t = torch.FloatTensor(A_tmp_np).to(device)
    A_tmp_t.requires_grad_(True)

    X_tmp = torch.FloatTensor(feat_np[V_tmp, :]).to(device)
    true_deg_tmp_t = torch.FloatTensor(
        true_degree_np(orig_deg_full, target, orig_neighbors, overrides, V_tmp)
    ).to(device)

    logits = sgc_subgraph_forward(
        A_tmp_t, X_tmp, W_matrix, SGC_K, SGC_EPSILON, true_deg_tmp_t
    )
    log_p = F.log_softmax(logits, dim=1)
    loss = log_p[t_idx, ct_prime] - log_p[t_idx, ct]
    loss.backward()

    with torch.no_grad():
        grad = A_tmp_t.grad.clone()
        grad = (grad + grad.T) / 2.0
        cand_local = torch.as_tensor([node2idx[u] for u in Vp_cands], device=device)
        g_cand = grad[t_idx, cand_local]
        a_cand = A_tmp_t.detach()[t_idx, cand_local]
        flip_gain = (g_cand * (1.0 - 2.0 * a_cand)).cpu().numpy()
        coarse_scores = sorted(
            zip(Vp_cands, flip_gain.tolist()), key=lambda x: x[1], reverse=True
        )

    del A_tmp_t, X_tmp, logits, true_deg_tmp_t
    free_memory()

    coarse_pool = [u for u, _ in coarse_scores]
    if ablation_no_exact:
        return coarse_pool[:budget]

    # Stage 2: Adaptive candidate sizing
    n_cap = int(np.ceil(beta * np.sqrt(P * B)))
    n_exact = int(min(P, max(B, n_cap)))
    n_exact = safe_batch_size(n_exact, S + 1, feat_np.shape[1])

    exact_candidates = coarse_pool[:n_exact]
    fallback_candidates = coarse_pool[n_exact:]

    # Stage 3: Exact scoring for candidate re-ranking
    Vs_list = sorted(Vs)
    m = len(Vs_list)
    t_trial_idx = Vs_list.index(target)
    n_sub2 = m + 1
    cand_arr = np.array(exact_candidates)

    A_vs_vs = extract_local_dense(adj_csr, target, overrides, Vs_list)
    A_vs_cand = extract_local_rect(adj_csr, target, overrides, Vs_list, exact_candidates)
    X_vs = feat_np[np.array(Vs_list), :]
    X_cand = feat_np[cand_arr, :]

    A_batch_base = np.zeros((n_exact, n_sub2, n_sub2), dtype=np.float32)
    A_batch_base[:, :m, :m] = A_vs_vs[None, :, :]
    A_batch_base[:, :m, m] = A_vs_cand.T
    A_batch_base[:, m, :m] = A_vs_cand.T

    X_batch = np.tile(X_vs[None, :, :], (n_exact, 1, 1))
    X_batch = np.concatenate([X_batch, X_cand[:, None, :]], axis=1)

    true_deg_vs = true_degree_np(orig_deg_full, target, orig_neighbors, overrides, Vs_list)
    true_deg_cand = true_degree_np(
        orig_deg_full, target, orig_neighbors, overrides, exact_candidates
    )
    true_deg_batch_base = np.zeros((n_exact, n_sub2), dtype=np.float32)
    true_deg_batch_base[:, :m] = true_deg_vs[None, :]
    true_deg_batch_base[:, m] = true_deg_cand

    missing_agg_full = missing_neighbor_agg(adj_csr, orig_deg_full, feat_np, set(Vs_list))
    missing_agg_cand_t = torch.FloatTensor(missing_agg_full[cand_arr]).to(device)

    A_base_t = torch.FloatTensor(A_batch_base).to(device)
    X_batch_t = torch.FloatTensor(X_batch).to(device)
    true_deg_base_t = torch.FloatTensor(true_deg_batch_base).to(device)

    with torch.no_grad():
        logits_base = sgc_subgraph_forward_batched(
            A_base_t, X_batch_t, W_matrix, SGC_K, SGC_EPSILON, true_deg_base_t
        )
        log_p_base = F.log_softmax(logits_base, dim=-1)
        score_base = log_p_base[:, t_trial_idx, ct_prime] - log_p_base[:, t_trial_idx, ct]

        A_batch_try = A_batch_base.copy()
        A_batch_try[:, t_trial_idx, m] = 1.0
        A_batch_try[:, m, t_trial_idx] = 1.0
        A_try_t = torch.FloatTensor(A_batch_try).to(device)

        true_deg_try_t = true_deg_base_t.clone()
        true_deg_try_t[:, t_trial_idx] += 1.0
        true_deg_try_t[:, m] += 1.0

        cand_scale_try = 1.0 / torch.sqrt(true_deg_try_t[:, m] + 1.0)
        boundary_correction = torch.zeros(
            (n_exact, n_sub2, feat_np.shape[1]), dtype=torch.float32, device=device
        )
        boundary_correction[:, m, :] = missing_agg_cand_t * cand_scale_try.unsqueeze(1)

        logits_try = sgc_subgraph_forward_batched(
            A_try_t, X_batch_t, W_matrix, SGC_K, SGC_EPSILON, true_deg_try_t,
            boundary_correction=boundary_correction,
        )
        log_p_try = F.log_softmax(logits_try, dim=-1)
        score_try = log_p_try[:, t_trial_idx, ct_prime] - log_p_try[:, t_trial_idx, ct]
        exact_deltas = (score_try - score_base).detach().cpu().numpy()

    exact_scores = sorted(
        zip(exact_candidates, exact_deltas.tolist()), key=lambda x: x[1], reverse=True
    )
    exact_ranked = [u for u, _ in exact_scores]

    del A_base_t, X_batch_t, A_try_t, logits_base, logits_try
    del true_deg_base_t, true_deg_try_t, missing_agg_cand_t, boundary_correction
    free_memory()

    return (exact_ranked + fallback_candidates)[:budget]


def aes_attack(surrogate, S_full, feat_np, adj, labels_np, target, budget,
               k_hop=DEFAULT_K_HOP, beta=DEFAULT_BETA, ablation_no_exact=False):
    """Run AES targeted structure poisoning attack for a single target node."""
    adj_csr = adj.tocsr() if sp.issparse(adj) else sp.csr_matrix(adj)
    overrides = {}
    orig_deg_full = np.asarray(adj_csr.sum(1)).flatten().astype(np.float32)
    orig_neighbors = set(adj_csr.getrow(target).indices.tolist())

    ct = int(labels_np[target])
    with torch.no_grad():
        proba = surrogate.predict_proba(S_full)[target].clone()
    proba[ct] = -1e9
    ct_prime = int(proba.argmax().item())

    W_matrix = surrogate.W.weight.T.detach()
    Vs = bfs_khop(adj_csr, target, k_hop)

    Vp_hat = select_potential_nodes(
        adj_csr, overrides, feat_np, labels_np, target, ct, ct_prime,
        Vs, budget, W_matrix, orig_deg_full, orig_neighbors,
        beta=beta, ablation_no_exact=ablation_no_exact,
    )

    V_sub = sorted(set(Vs) | set(Vp_hat))
    node2idx = {v: i for i, v in enumerate(V_sub)}
    t_idx = node2idx[target]
    X_sub = torch.FloatTensor(feat_np[V_sub, :]).to(device)

    if len(V_sub) < 2:
        return adj_csr.copy()

    # Greedy edge selection with early stopping
    for _ in range(budget):
        n_v = len(V_sub)
        A_sub_np = extract_local_dense(adj_csr, target, overrides, V_sub)
        true_deg_sub_t = torch.FloatTensor(
            true_degree_np(orig_deg_full, target, orig_neighbors, overrides, V_sub)
        ).to(device)

        missing_agg_full = missing_neighbor_agg(
            adj_csr, orig_deg_full, feat_np, set(V_sub)
        )
        missing_agg_vsub_t = torch.FloatTensor(
            missing_agg_full[np.array(V_sub)]
        ).to(device)

        with torch.no_grad():
            A_cur_t = torch.FloatTensor(A_sub_np).to(device)
            logits_cur = sgc_subgraph_forward(
                A_cur_t, X_sub, W_matrix, SGC_K, SGC_EPSILON, true_deg_sub_t
            )
            log_p_cur = F.log_softmax(logits_cur, dim=1)
            score_cur = float(
                (log_p_cur[t_idx, ct_prime] - log_p_cur[t_idx, ct]).item()
            )

        j_indices = torch.tensor(
            [j for j in range(n_v) if j != t_idx], device=device
        )
        chunk_size = safe_batch_size(j_indices.shape[0], n_v, feat_np.shape[1])

        best_delta_overall, best_j_overall = 0.0, -1
        with torch.no_grad():
            for c_start in range(0, j_indices.shape[0], chunk_size):
                j_chunk = j_indices[c_start:c_start + chunk_size]
                batch_idx = torch.arange(j_chunk.shape[0], device=device)

                A_batch = A_cur_t.unsqueeze(0).repeat(j_chunk.shape[0], 1, 1)
                old_vals = A_cur_t[t_idx, j_chunk]
                new_vals = 1.0 - old_vals
                A_batch[batch_idx, t_idx, j_chunk] = new_vals
                A_batch[batch_idx, j_chunk, t_idx] = new_vals

                flip_delta = new_vals - old_vals
                true_deg_b = true_deg_sub_t.unsqueeze(0).repeat(j_chunk.shape[0], 1).clone()
                true_deg_b[batch_idx, t_idx] += flip_delta
                true_deg_b[batch_idx, j_chunk] += flip_delta

                cand_scale_try = 1.0 / torch.sqrt(true_deg_b[batch_idx, j_chunk] + 1.0)
                boundary_correction = torch.zeros(
                    (j_chunk.shape[0], n_v, feat_np.shape[1]),
                    dtype=torch.float32,
                    device=device,
                )
                boundary_correction[batch_idx, j_chunk, :] = (
                    missing_agg_vsub_t[j_chunk] * cand_scale_try.unsqueeze(1)
                )

                logits_try_b = sgc_subgraph_forward_batched(
                    A_batch, X_sub, W_matrix, SGC_K, SGC_EPSILON, true_deg_b,
                    boundary_correction=boundary_correction,
                )
                log_p_try_b = F.log_softmax(logits_try_b, dim=-1)
                scores_try_b = (
                    log_p_try_b[:, t_idx, ct_prime] - log_p_try_b[:, t_idx, ct]
                )
                deltas_b = scores_try_b - score_cur

                chunk_best_delta, chunk_best_b = deltas_b.max(dim=0)
                if chunk_best_delta.item() > best_delta_overall:
                    best_delta_overall = chunk_best_delta.item()
                    best_j_overall = int(j_chunk[chunk_best_b].item())

                del A_batch, logits_try_b, deltas_b, scores_try_b, log_p_try_b
                del true_deg_b, boundary_correction, cand_scale_try

        if best_delta_overall <= 0.0 or best_j_overall < 0:
            del A_cur_t, logits_cur, true_deg_sub_t, missing_agg_vsub_t
            free_memory()
            break

        v_global = V_sub[best_j_overall]
        new_val = 1.0 - float(A_sub_np[t_idx, best_j_overall])
        overrides[v_global] = new_val

        # Expand V_sub when an edge is added
        if new_val == 1.0:
            new_Vs = bfs_khop(adj_csr, target, k_hop, overrides=overrides)
            for new_node in sorted(new_Vs):
                if new_node not in node2idx:
                    node2idx[new_node] = len(V_sub)
                    V_sub.append(new_node)
                    nf = torch.FloatTensor(feat_np[new_node:new_node + 1, :]).to(device)
                    X_sub = torch.cat([X_sub, nf], dim=0)
            t_idx = node2idx[target]

        del A_cur_t, logits_cur, true_deg_sub_t, missing_agg_vsub_t
        free_memory()

    if overrides:
        adj_lil = adj_csr.tolil()
        for v, val in overrides.items():
            adj_lil[target, v] = val
            adj_lil[v, target] = val
        return adj_lil.tocsr()
    return adj_csr.copy()


# ---------------------------------------------------------------------------
# Poisoning evaluation & benchmark runner
# ---------------------------------------------------------------------------
def evaluate_poisoning(modified_adj, features, labels,
                       idx_train, idx_val, target, base_seed):
    adj_sp = sp.csr_matrix(modified_adj)
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else labels
    successes, margins = [], []
    for rep in range(N_REPEAT):
        set_seed(base_seed + rep)
        victim = GCN(
            nfeat=features.shape[1],
            nclass=int(labels_np.max()) + 1,
            nhid=16,
            dropout=0.5,
            with_relu=True,
            with_bias=True,
            device=device,
        ).to(device)
        victim.fit(features, adj_sp, labels, idx_train, idx_val, verbose=False)
        out = victim.predict(features, adj_sp)
        pred = out.argmax(1).cpu().numpy()
        successes.append(bool(pred[target] != labels_np[target]))
        margins.append(compute_margin_gt(out, target, int(labels_np[target])))
        del victim, out
        free_memory()
    return {
        'asr_p': float(np.mean(successes)),
        'margin': float(np.mean(margins)),
    }


def run_one_seed(dataset_name, seed, k_hop, beta, ablation_no_exact, data_root):
    set_seed(seed)
    adj, features, labels = load_dataset(dataset_name, data_root=data_root)
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else labels
    feat_np = (
        features.toarray().astype(np.float32)
        if sp.issparse(features)
        else np.array(features, dtype=np.float32)
    )
    degrees = np.array(adj.sum(1)).flatten()

    idx_train, idx_val, idx_test = create_split(labels, seed)
    clean_victim = train_clean_victim(adj, features, labels, idx_train, idx_val)
    targets = select_targets(adj, features, labels, idx_test, clean_victim)
    del clean_victim
    free_memory()

    surrogate, S_full = train_sgc_surrogate(adj, features, labels_np, idx_train)

    records = []
    for i, target in enumerate(targets):
        target = int(target)
        budget = int(degrees[target])
        if budget == 0:
            continue

        modified_adj = aes_attack(
            surrogate, S_full, feat_np, adj, labels_np, target, budget,
            k_hop=k_hop, beta=beta, ablation_no_exact=ablation_no_exact,
        )
        metrics = evaluate_poisoning(
            modified_adj, features, labels, idx_train, idx_val,
            target, base_seed=seed * 100000 + i * 1000,
        )
        dac = compute_dac(adj, modified_adj)
        records.append({
            'node': target,
            'budget': budget,
            'asr_p': metrics['asr_p'],
            'margin': metrics['margin'],
            'dac': float(dac),
        })
        print(
            f'  [{dataset_name} | seed={seed} | {i + 1:02d}/{len(targets)}] '
            f'node={target}, B={budget}, ASR-P={metrics["asr_p"] * 100:.1f}%, '
            f'Margin={metrics["margin"]:.4f}, DAC={dac:.4e}'
        )

    del surrogate, S_full
    free_memory()
    return records


def summarize_by_seed(records_by_seed):
    seed_stats = {}
    for seed, recs in records_by_seed.items():
        if not recs:
            continue
        seed_stats[seed] = {
            'asr_p': float(np.mean([r['asr_p'] for r in recs])),
            'margin': float(np.mean([r['margin'] for r in recs])),
            'dac': float(np.mean([r['dac'] for r in recs])),
        }

    def mean_std(key):
        vals = [seed_stats[s][key] for s in seed_stats]
        return float(np.mean(vals)), float(np.std(vals))

    asr_m, asr_s = mean_std('asr_p')
    mar_m, mar_s = mean_std('margin')
    dac_m, dac_s = mean_std('dac')
    return {
        'asr_p_mean': asr_m * 100.0,
        'asr_p_std': asr_s * 100.0,
        'margin_mean': mar_m,
        'margin_std': mar_s,
        'dac_mean': dac_m,
        'dac_std': dac_s,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description='AES: Adaptive Exact Scoring on Subgraphs'
    )
    parser.add_argument(
        '--datasets', nargs='+', default=DEFAULT_DATASETS,
        choices=DEFAULT_DATASETS, help='Benchmark datasets to evaluate.'
    )
    parser.add_argument(
        '--seeds', nargs='+', type=int, default=DEFAULT_SEEDS,
        help='Random seeds for data splits.'
    )
    parser.add_argument(
        '--khop', type=int, default=DEFAULT_K_HOP,
        help='Local subgraph radius h (default: 2).'
    )
    parser.add_argument(
        '--beta', type=float, default=DEFAULT_BETA,
        help='Candidate-number coefficient beta (default: 0.3).'
    )
    parser.add_argument(
        '--no-exact', action='store_true',
        help='Ablation mode (AES-noExact): skip exact candidate re-ranking.'
    )
    parser.add_argument(
        '--data-root', type=str, default='./data',
        help='Directory for downloading/loading datasets.'
    )
    parser.add_argument(
        '--save-dir', type=str, default='./results',
        help='Directory to save the summary JSON file.'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    variant = 'AES-noExact' if args.no_exact else 'AES'
    print(f'Device: {device} | Variant: {variant} | h={args.khop} | beta={args.beta}')

    summary = {}
    for ds in args.datasets:
        records_by_seed = {}
        for seed in args.seeds:
            records_by_seed[seed] = run_one_seed(
                ds, seed, args.khop, args.beta, args.no_exact, args.data_root
            )
        summary[ds] = summarize_by_seed(records_by_seed)

    print('\n' + '=' * 76)
    print(f'  Summary ({variant}, h={args.khop}, beta={args.beta})')
    print('=' * 76)
    print(f'  {"Dataset":<12} {"ASR-P (%)":>18} {"Margin":>20} {"DAC":>14}')
    print('  ' + '-' * 70)
    for ds in args.datasets:
        s = summary[ds]
        print(
            f'  {ds:<12} '
            f'{s["asr_p_mean"]:>7.2f} ± {s["asr_p_std"]:<5.2f}   '
            f'{s["margin_mean"]:>8.4f} ± {s["margin_std"]:<6.4f}   '
            f'{s["dac_mean"]:>12.4e}'
        )
    avg_asr = np.mean([summary[ds]['asr_p_mean'] for ds in args.datasets])
    print('  ' + '-' * 70)
    print(f'  Average ASR-P: {avg_asr:.2f}%')

    out_path = os.path.join(
        args.save_dir, f'summary_{variant}_h{args.khop}_beta{args.beta}.json'
    )
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f'Saved summary to {out_path}')


if __name__ == '__main__':
    main()
