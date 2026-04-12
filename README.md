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


---

## Environment Setup

Recommended Python version

---

## Running the Code

Run the default experiment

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
