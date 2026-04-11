from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset

from fed_graph_recovery.data.datasets import build_client_loader
from fed_graph_recovery.utils.common import copy_state_dict


class ClientTrainer:
    def __init__(self, device: torch.device, batch_size: int, local_epochs: int, lr: float, momentum: float, weight_decay: float):
        self.device = device
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.criterion = nn.CrossEntropyLoss()

    def train_one_client(self, global_model: nn.Module, client_dataset: Dataset) -> Tuple[Dict[str, torch.Tensor], int, float]:
        model = type(global_model)()
        model.load_state_dict(copy_state_dict(global_model.state_dict()))
        model.to(self.device)
        model.train()

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

        loader = build_client_loader(client_dataset, self.batch_size, shuffle=True)
        total_loss = 0.0
        total_samples = 0

        for _ in range(self.local_epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = model(x)
                loss = self.criterion(logits, y)
                loss.backward()
                optimizer.step()
                bs = x.size(0)
                total_loss += loss.item() * bs
                total_samples += bs

        local_state = copy_state_dict(model.state_dict())
        update = {
            k: local_state[k] - global_model.state_dict()[k].detach().cpu()
            for k in local_state
        }
        avg_loss = total_loss / max(total_samples, 1)
        return update, len(client_dataset), avg_loss
