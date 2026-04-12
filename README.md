# GSRFL: Parsimonious and Private Federated Learning via Graph-based Sampling and Recovery

Official implementation of the paper:

**Parsimonious and Private Federated Learning via Graph-based Sampling and Recovery**

This repository implements **GSRFL**, a communication-efficient federated learning framework that leverages graph signal recovery to reconstruct missing client updates under sparse participation.

---

## Overview

Federated learning systems often rely on partial client participation to reduce communication overhead. However, when client data distributions are heterogeneous, aggregating updates from only a small subset of clients may introduce bias.

GSRFL addresses this challenge by modeling client updates as **graph signals** over a learned client similarity graph. Instead of requiring complex client selection strategies, the framework randomly samples a small subset of clients and **recovers the updates of the unsampled clients using graph signal recovery** before aggregation.

The framework is also compatible with **differentially private local training (DPSGD)**.

---

## Training Pipeline

The overall training procedure of GSRFL consists of four stages:

1. **Warm-up Phase**

   All clients participate in the initial training rounds to collect update information.

2. **Client Graph Construction**

   The server constructs a client similarity graph based on historical updates.

3. **Client Sampling**

   In later rounds, only a subset of clients is randomly sampled.

4. **Graph Signal Recovery**

   The server recovers the updates of unsampled clients using graph signal recovery before performing aggregation.

---

## Repository Structure

```text
GSRFL/
│
├── fed_graph_recovery/
│   │
│   ├── data/
│   │   Dataset loading and client data partitioning.
│   │
│   ├── models/
│   │   Neural network model definitions.
│   │
│   ├── fl/
│   │   Core federated learning components.
│   │   ├── server.py
│   │   │   Server-side training loop and orchestration.
│   │   │
│   │   ├── client.py
│   │   │   Local client training implementation.
│   │   │
│   │   ├── aggregation.py
│   │   │   Model aggregation functions.
│   │   │
│   │   └── graph_recovery.py
│   │       Graph construction and update recovery algorithms.
│   │
│   └── utils/
│       Utility functions.
│       ├── config.py
│       ├── io.py
│       └── seed.py
│
├── requirements.txt
│   Python dependencies.
│
└── README.md
    Project documentation.
```

---

## Environment Setup

Recommended Python version

```text
Python 3.9+
```
Create a Conda Environment
```text
conda create -n gsrfl python=3.9
conda activate gsrfl
pip install -r requirements.txt
```
Typical dependencies include:
```text
torch
numpy
scikit-learn
matplotlib
opacus
```

---

## Running the Code

```text
python -m fed_graph_recovery.main
```

---

## Flexible Configuration

The framework is designed with a modular structure, allowing users to easily switch between different datasets and model architectures.

Datasets and models can be configured through the experiment configuration file located at

`fed_graph_recovery/utils/config.py`.

## Supported Datasets

The current implementation supports the following datasets:

- **MNIST**
- **FashionMNIST**
- **CIFAR-10**
- **TinyImageNet**

Dataset loading and preprocessing are implemented in

`fed_graph_recovery/data/`

Users can easily add new datasets by extending the dataset loading module.

---

## Supported Models

The framework currently supports the following neural network architectures:

- **Simple CNN** – a lightweight convolutional neural network suitable for smaller datasets such as MNIST and FashionMNIST.
- **CNN** – a standard convolutional neural network used for image classification tasks.
- **ShuffleNet** – an efficient convolutional neural network designed for larger datasets such as CIFAR-10 and TinyImageNet.

Model implementations are located in

`fed_graph_recovery/models/`

The modular design allows users to easily integrate additional model architectures.

---

## Citation

If you use this repository, please cite

```bibtex
@inproceedings{gsrfl2025,
  title={Parsimonious and Private Federated Learning via Graph-based Sampling and Recovery},
  author={Liu, Shuainan and Fang, Zhongshuo and Ji, Tianxi and Li, Pan},
  booktitle={ACM MobiHoc},
  year={2025}
}
