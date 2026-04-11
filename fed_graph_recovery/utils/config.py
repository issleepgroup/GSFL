from dataclasses import dataclass
from sympy import true


@dataclass
class Config:
    # Reproducibility
    seed: int = 42
    device: str = "cuda"

    # Dataset and federated data partition settings
    dataset: str = "fashionmnist"
    data_dir: str = "./data"
    iid: bool = False
    num_clients: int = 100
    samples_per_client: int = 500
    shard_per_client: int = 2

    # Model architecture selection
    model_name: str = "mnistcnn"

    # Training hyperparameters
    rounds: int = 50
    local_epochs: int = 1
    batch_size: int = 32
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0

    # Client participation strategy
    warmup_rounds: int = 10
    sample_clients: int = 10

    # Graph-based gradient recovery parameters
    use_recovery: bool = True
    graph_topk: int = 10
    graph_metric: str = "cosine"
    laplacian_type: str = "symmetric"  # symmetric | random_walk | identity_minus_adj
    low_freq_rank: int = 10
    ridge_lambda: float = 1e-4
    recovery_weight: float = 0.1
    relation_update_interval: int = 0

    # Logging and experiment output
    save_dir: str = "./outputs"
    experiment_name: str = "graph_recovery"
    log_interval: int = 1

    # Evaluation frequency
    eval_every: int = 1


def default_config() -> Config:
    return Config()