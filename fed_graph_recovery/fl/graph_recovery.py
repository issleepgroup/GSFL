from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> np.ndarray:
    arrays = []
    for _, val in state_dict.items():
        arrays.append(val.detach().cpu().numpy().reshape(-1))
    return np.concatenate(arrays, axis=0)


def unflatten_vector_to_state_dict(vector: np.ndarray, template_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    offset = 0
    for k, v in template_state.items():
        numel = v.numel()
        chunk = vector[offset:offset + numel]
        out[k] = torch.from_numpy(chunk.reshape(v.shape)).to(dtype=v.dtype)
        offset += numel
    return out


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    normalized = vectors / norms
    sim = normalized @ normalized.T
    sim = np.maximum(sim, 0.0)
    np.fill_diagonal(sim, 0.0)
    return sim


def build_relation_matrix_from_updates(
    client_updates: Dict[int, Dict[str, torch.Tensor]],
    num_clients: int,
    metric: str = "cosine",
    topk: int = 10,
) -> np.ndarray:
    vectors = []
    for cid in range(num_clients):
        if cid not in client_updates:
            raise ValueError(f"Missing update for client {cid} during relation graph construction.")
        vectors.append(flatten_state_dict(client_updates[cid]))
    matrix = np.stack(vectors, axis=0)

    if metric == "cosine":
        A = cosine_similarity_matrix(matrix)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    if topk > 0:
        new_A = np.zeros_like(A)
        for i in range(A.shape[0]):
            idx = np.argsort(A[i])[-topk:]
            new_A[i, idx] = A[i, idx]
        A = np.maximum(new_A, new_A.T)

    row_sum = A.sum(axis=1, keepdims=True)
    row_sum = np.clip(row_sum, 1e-12, None)
    A = A / row_sum
    return A


def build_laplacian(A: np.ndarray, laplacian_type: str = "symmetric") -> np.ndarray:
    N = A.shape[0]
    if laplacian_type == "identity_minus_adj":
        return np.eye(N) - A

    degree = A.sum(axis=1)
    if laplacian_type == "random_walk":
        D_inv = np.diag(1.0 / np.clip(degree, 1e-12, None))
        return np.eye(N) - D_inv @ A

    if laplacian_type == "symmetric":
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(degree, 1e-12, None)))
        return np.eye(N) - D_inv_sqrt @ A @ D_inv_sqrt

    raise ValueError(f"Unsupported laplacian_type: {laplacian_type}")


def recover_all_updates(
    known_clients: List[int],
    known_updates: Dict[int, Dict[str, torch.Tensor]],
    relation_matrix: np.ndarray,
    num_clients: int,
    template_state: Dict[str, torch.Tensor],
    low_freq_rank: int,
    ridge_lambda: float,
) -> Dict[int, Dict[str, torch.Tensor]]:
    if len(known_clients) == 0:
        raise ValueError("known_clients cannot be empty.")

    A = relation_matrix
    L = build_laplacian(A, laplacian_type="symmetric")
    eigvals, eigvecs = np.linalg.eigh(L)
    r = min(low_freq_rank, len(known_clients), num_clients)
    U_r = eigvecs[:, :r]

    x_S = np.stack([flatten_state_dict(known_updates[cid]) for cid in known_clients], axis=0)  # (K, D)
    U_r_S = U_r[known_clients, :]  # (K, r)

    lhs = U_r_S.T @ U_r_S + ridge_lambda * np.eye(r)
    rhs = U_r_S.T @ x_S
    coeff = np.linalg.solve(lhs, rhs)
    x_hat = U_r @ coeff

    recovered = {}
    for cid in range(num_clients):
        recovered[cid] = unflatten_vector_to_state_dict(x_hat[cid], template_state)
    return recovered


def merge_real_and_recovered_updates(
    real_updates: Dict[int, Dict[str, torch.Tensor]],
    recovered_updates: Dict[int, Dict[str, torch.Tensor]],
    known_clients: List[int],
    recovery_weight: float,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, float]]:
    all_updates = {}
    weights = {}
    known_set = set(known_clients)

    for cid, upd in recovered_updates.items():
        if cid in known_set:
            all_updates[cid] = real_updates[cid]
            weights[cid] = 1.0
        else:
            scaled_upd = {k: v * recovery_weight for k, v in upd.items()}
            all_updates[cid] = scaled_upd
            weights[cid] = 1.0
    return all_updates, weights
