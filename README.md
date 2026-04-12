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

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{gsrfl2025,
title={Parsimonious and Private Federated Learning via Graph-based Sampling and Recovery},
author={Liu, Shuainan and Fang, Zhongshuo and Ji, Tianxi and Li, Pan},
booktitle={ACM MobiHoc},
year={2025}
}
