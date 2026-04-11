# GSRFL

This repository provides an implementation of a federated learning simulation framework with a graph-based gradient recovery mechanism.

The code allows experiments where only a subset of clients participates in each round, while the server attempts to recover missing client updates using a client relationship graph.

---

## Project Structure

```
GSRFL/
│
├── fed_graph_recovery/              # Main source code
│
│   ├── data/                        # Dataset loading and partitioning
│   │   ├── datasets.py
│   │   └── partition.py
│   │
│   ├── fl/                          # Federated learning core logic
│   │   ├── aggregation.py           # Aggregation algorithms
│   │   ├── client.py                # Client-side training
│   │   ├── evaluate.py              # Model evaluation
│   │   ├── graph_recovery.py        # Gradient recovery implementation
│   │   └── server.py                # Server-side training logic
│   │
│   ├── models/                      # Neural network models
│   │   ├── cnn.py
│   │   └── factory.py
│   │
│   ├── utils/                       # Utility functions
│   │   ├── common.py
│   │   ├── config.py
│   │   └── io.py
│   │
│   ├── main.py                      # Main entry for training
│   └── __init__.py
│
├── requirements.txt                 # Python dependencies
└── README.md
```

---

# Main Entry File

The main entry point of the project is:

```
fed_graph_recovery/main.py
```

---

# Environment Setup

Recommended Python version:

```
Python 3.8+
```

### Create a Conda Environment

```bash
conda create -n gsrfl python=3.9
conda activate gsrfl
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

Typical dependencies include:

```
torch
numpy
scikit-learn
matplotlib
```

---

# Running Experiments

Run the federated learning simulation with:

```bash
python fed_graph_recovery/main.py
```

This will start training using the default configuration.

---

# Important Parameters

Some key parameters can be modified in the configuration file.

| Parameter | Description |
|-----------|-------------|
| num_clients | total number of clients |
| clients_per_round | number of selected clients per round |
| rounds | total number of training rounds |
| warmup_rounds | number of rounds where all clients participate |
| dataset | dataset used for training |

Example configuration:

```
num_clients = 100
clients_per_round = 10
rounds = 50
warmup_rounds = 5
```

---

# Training Workflow

The training process consists of two stages.

### Warm-up Stage

During the first rounds:

- All clients participate in training
- The server collects gradients from all clients
- A client relationship graph is constructed

### Recovery Stage

After warm-up:

1. A subset of clients is selected each round
2. Selected clients upload gradients
3. Missing client gradients are recovered using the relationship graph
4. The server aggregates both real and recovered gradients
5. The global model is updated

---

# Output

During training, the program prints information such as:

```
Round 1
Selected clients: [3, 5, 12, 41]

Accuracy: 0.742
Server time: 0.83s
Communication cost: 5MB
```

The output includes:

- selected clients per round
- model accuracy
- server computation time
- communication overhead

---

# Datasets

The framework supports common datasets such as:

- CIFAR-10
- MNIST
- Fashion-MNIST

Datasets will be automatically downloaded if they are not found locally.

---

# Modifying the Model

The neural network model can be modified in:

```
fed_graph_recovery/model.py
```

You can replace the architecture or adjust model parameters for your experiments.

---

# Reproducibility

To reproduce experiments, keep the following settings consistent:

- random seed
- dataset partition
- number of clients
- client participation ratio
- training rounds

---

# Contact

If you encounter issues while running the code, please open an issue on GitHub.
