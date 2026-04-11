from typing import Dict
import torch


def weighted_average_updates(
    client_updates: Dict[int, Dict[str, torch.Tensor]],
    client_weights: Dict[int, float]
) -> Dict[str, torch.Tensor]:
    """
    Compute weighted average of client updates (FedAvg-style aggregation).
    """

    # Initialize the averaged update with zeros (same shape as model parameters)
    first_key = next(iter(client_updates))
    avg_update = {k: torch.zeros_like(v) for k, v in client_updates[first_key].items()}

    # Normalize aggregation weights
    total_weight = sum(client_weights.values())
    if total_weight <= 0:
        raise ValueError("Total aggregation weight must be positive.")

    # Accumulate weighted updates from all participating clients
    for cid, update in client_updates.items():
        w = client_weights[cid] / total_weight
        for k in avg_update:
            avg_update[k] += update[k] * w

    return avg_update


@torch.no_grad()
def apply_update_to_global(
    global_model: torch.nn.Module,
    avg_update: Dict[str, torch.Tensor]
) -> None:
    """
    Apply the aggregated update to the global model parameters.
    """

    current_state = global_model.state_dict()

    # Update each parameter: θ ← θ + aggregated_update
    for k in current_state:
        current_state[k].copy_(current_state[k] + avg_update[k].to(current_state[k].device))