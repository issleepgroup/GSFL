from collections import defaultdict
from typing import Dict, List

import numpy as np


def iid_partition(labels: np.ndarray, num_clients: int, samples_per_client: int, seed: int) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)
    needed = num_clients * samples_per_client
    if needed > len(indices):
        raise ValueError("Not enough samples for the requested iid partition.")
    indices = indices[:needed]
    client_dict = {}
    for cid in range(num_clients):
        start = cid * samples_per_client
        end = (cid + 1) * samples_per_client
        client_dict[cid] = indices[start:end].tolist()
    return client_dict


def noniid_shard_partition(labels: np.ndarray, num_clients: int, samples_per_client: int, shard_per_client: int, seed: int) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    total_needed = num_clients * samples_per_client
    if total_needed > len(labels):
        raise ValueError("Not enough samples for the requested non-IID partition.")

    num_shards = num_clients * shard_per_client
    shard_size = total_needed // num_shards
    if shard_size * num_shards != total_needed:
        raise ValueError("total_needed must be divisible by num_shards.")

    sorted_indices = np.argsort(labels)[:total_needed]
    shards = [sorted_indices[i * shard_size:(i + 1) * shard_size].tolist() for i in range(num_shards)]
    rng.shuffle(shards)

    client_dict = defaultdict(list)
    shard_ptr = 0
    for cid in range(num_clients):
        for _ in range(shard_per_client):
            client_dict[cid].extend(shards[shard_ptr])
            shard_ptr += 1
    return dict(client_dict)
