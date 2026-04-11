from typing import Dict, Tuple

import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from fed_graph_recovery.data.partition import iid_partition, noniid_shard_partition


class ClientDataset(Subset):
    pass


def _get_transforms(dataset_name: str):
    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

    if dataset_name == "fashionmnist":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])

    if dataset_name == "cifar10":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_datasets(dataset_name: str, data_dir: str) -> Tuple[Dataset, Dataset, np.ndarray]:
    dataset_name = dataset_name.lower()
    transform = _get_transforms(dataset_name)

    if dataset_name == "mnist":
        train_ds = datasets.MNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform
        )
        test_ds = datasets.MNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=transform
        )

    elif dataset_name == "fashionmnist":
        train_ds = datasets.FashionMNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform
        )
        test_ds = datasets.FashionMNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=transform
        )

    elif dataset_name == "cifar10":
        train_ds = datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=transform
        )
        test_ds = datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=True,
            transform=transform
        )

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    labels = np.array(train_ds.targets)
    return train_ds, test_ds, labels


def build_client_datasets(
    dataset_name: str,
    data_dir: str,
    num_clients: int,
    samples_per_client: int,
    iid: bool,
    shard_per_client: int,
    seed: int,
):
    train_ds, test_ds, labels = load_datasets(dataset_name, data_dir)

    if iid:
        client_indices = iid_partition(labels, num_clients, samples_per_client, seed)
    else:
        client_indices = noniid_shard_partition(
            labels, num_clients, samples_per_client, shard_per_client, seed
        )

    client_datasets: Dict[int, Dataset] = {
        cid: ClientDataset(train_ds, indices)
        for cid, indices in client_indices.items()
    }

    return client_datasets, test_ds


def build_client_loader(client_dataset: Dataset, batch_size: int, shuffle: bool = True) -> DataLoader:
    return DataLoader(client_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def build_test_loader(test_dataset: Dataset, batch_size: int) -> DataLoader:
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)