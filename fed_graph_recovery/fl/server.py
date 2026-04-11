from typing import Dict, List, Optional

import csv
import os
import time
import numpy as np
import torch

from fed_graph_recovery.fl.aggregation import apply_update_to_global, weighted_average_updates
from fed_graph_recovery.fl.client import ClientTrainer
from fed_graph_recovery.fl.evaluate import evaluate
from fed_graph_recovery.fl.graph_recovery import (
    build_relation_matrix_from_updates,
    merge_real_and_recovered_updates,
    recover_all_updates,
)
from fed_graph_recovery.models.factory import build_model


class FederatedServer:
    """
    Central server that orchestrates the federated learning process.

    Responsibilities:
    - client sampling
    - collecting local updates
    - optional graph-based gradient recovery
    - aggregation (FedAvg)
    - evaluation and logging
    """

    def __init__(self, config, client_datasets, test_loader, device):
        self.config = config
        self.client_datasets = client_datasets
        self.test_loader = test_loader
        self.device = device
        self.num_clients = config.num_clients

        # Initialize global model
        self.global_model = build_model(config.dataset, config.model_name).to(self.device)

        # Trainer used for client-side local training
        self.client_trainer = ClientTrainer(
            device=self.device,
            batch_size=config.batch_size,
            local_epochs=config.local_epochs,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )

        # Relation matrix representing similarity between client gradients
        self.relation_matrix: Optional[np.ndarray] = None

        # Random generator used for client sampling
        self.rng = np.random.default_rng(config.seed)

    def _get_model_size_mb(self) -> float:
        """Estimate model size to compute communication overhead."""
        total_params = sum(p.numel() for p in self.global_model.parameters())
        total_bytes = total_params * 4
        return total_bytes / 1024 / 1024

    def _save_history_to_csv(self, history, save_path: str):
        """Save round-by-round training statistics to CSV."""
        fieldnames = [
            "round",
            "mode",
            "num_selected",
            "effective_clients_for_aggregation",
            "avg_local_loss",
            "relation_time",
            "aggregation_time",
            "eval_time",
            "server_time",
            "round_time",
            "upload_overhead_mb",
            "test_loss",
            "test_accuracy",
            "best_test_acc",
            "selected_clients",
        ]

        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for record in history:
                row = {}
                for key in fieldnames:
                    row[key] = record.get(key, "")
                writer.writerow(row)

    def _sample_clients(self, round_idx: int) -> List[int]:
        """
        Client selection strategy.

        Warmup phase:
            all clients participate.

        After warmup:
            randomly sample a subset of clients.
        """
        if round_idx <= self.config.warmup_rounds:
            return list(range(self.num_clients))

        return sorted(
            self.rng.choice(
                self.num_clients,
                size=self.config.sample_clients,
                replace=False
            ).tolist()
        )

    def _collect_client_updates(self, selected_clients: List[int]):
        """
        Run local training on selected clients and collect their updates.
        """
        updates = {}
        sample_counts = {}
        losses = {}

        for cid in selected_clients:
            update, n_samples, avg_loss = self.client_trainer.train_one_client(
                self.global_model,
                self.client_datasets[cid],
            )
            updates[cid] = update
            sample_counts[cid] = n_samples
            losses[cid] = avg_loss

        return updates, sample_counts, losses

    def _maybe_build_relation_matrix(
        self,
        round_idx: int,
        updates: Dict[int, Dict[str, torch.Tensor]]
    ) -> None:
        """
        Build or update the client relation graph based on gradient similarity.
        This graph is later used for gradient recovery.
        """

        should_build = False

        if round_idx == self.config.warmup_rounds:
            should_build = True
        elif self.config.relation_update_interval > 0 and round_idx > self.config.warmup_rounds:
            should_build = (
                (round_idx - self.config.warmup_rounds) % self.config.relation_update_interval == 0
            )

        if should_build:
            if len(updates) != self.num_clients:
                return

            self.relation_matrix = build_relation_matrix_from_updates(
                updates,
                num_clients=self.num_clients,
                metric=self.config.graph_metric,
                topk=self.config.graph_topk,
            )

    def _aggregate_round(self, selected_clients, updates, sample_counts):
        """
        Aggregate client updates.

        Case 1:
            Standard FedAvg when
            - all clients participate
            - recovery disabled
            - relation graph not built

        Case 2:
            Graph-based gradient recovery is used to estimate
            missing client updates before aggregation.
        """

        if (
            (len(selected_clients) == self.num_clients)
            or (not self.config.use_recovery)
            or (self.relation_matrix is None)
        ):
            weights = {cid: float(sample_counts[cid]) for cid in selected_clients}
            avg_update = weighted_average_updates(updates, weights)
            apply_update_to_global(self.global_model, avg_update)
            return "fedavg_real_only", len(selected_clients)

        # Recover missing client updates using the relation graph
        template_state = next(iter(updates.values()))

        recovered_updates = recover_all_updates(
            known_clients=selected_clients,
            known_updates=updates,
            relation_matrix=self.relation_matrix,
            num_clients=self.num_clients,
            template_state=template_state,
            low_freq_rank=self.config.low_freq_rank,
            ridge_lambda=self.config.ridge_lambda,
        )

        # Merge real and recovered updates
        merged_updates, weights = merge_real_and_recovered_updates(
            real_updates=updates,
            recovered_updates=recovered_updates,
            known_clients=selected_clients,
            recovery_weight=self.config.recovery_weight,
        )

        avg_update = weighted_average_updates(merged_updates, weights)
        apply_update_to_global(self.global_model, avg_update)

        return "fedavg_with_graph_recovery", self.num_clients

    def run(self):
        """
        Main federated learning training loop.
        Each round performs:
        1. client sampling
        2. local training
        3. relation graph update (optional)
        4. aggregation
        5. evaluation
        """

        history = []
        best_test_acc = 0.0
        model_size_mb = self._get_model_size_mb()

        for round_idx in range(1, self.config.rounds + 1):

            round_start_time = time.time()

            # Client selection
            selected_clients = self._sample_clients(round_idx)

            # Local training
            updates, sample_counts, losses = self._collect_client_updates(selected_clients)

            # Relation graph construction
            relation_start_time = time.time()
            self._maybe_build_relation_matrix(round_idx, updates)
            relation_time = time.time() - relation_start_time

            # Aggregation step
            agg_start_time = time.time()
            mode, effective_clients = self._aggregate_round(selected_clients, updates, sample_counts)
            aggregation_time = time.time() - agg_start_time

            eval_time = 0.0

            # Communication overhead estimation
            upload_overhead_mb = len(selected_clients) * model_size_mb

            record = {
                "round": round_idx,
                "selected_clients": selected_clients,
                "num_selected": len(selected_clients),
                "effective_clients_for_aggregation": effective_clients,
                "mode": mode,
                "avg_local_loss": float(sum(losses.values()) / max(len(losses), 1)),
                "relation_time": relation_time,
                "aggregation_time": aggregation_time,
                "eval_time": 0.0,
                "upload_overhead_mb": upload_overhead_mb,
            }

            # Model evaluation
            if round_idx % self.config.eval_every == 0:

                eval_start_time = time.time()

                metrics = evaluate(self.global_model, self.test_loader, self.device)

                eval_time = time.time() - eval_start_time

                current_acc = float(metrics["accuracy"])
                best_test_acc = max(best_test_acc, current_acc)

                record.update({
                    "test_loss": float(metrics["loss"]),
                    "test_accuracy": current_acc,
                    "best_test_acc": best_test_acc,
                    "eval_time": eval_time,
                })

            round_time = time.time() - round_start_time

            record["server_time"] = relation_time + aggregation_time + eval_time
            record["round_time"] = round_time

            history.append(record)

            # Training progress logging
            if round_idx % self.config.log_interval == 0:

                msg = (
                    f"[Round {round_idx:03d}] "
                    f"mode={mode}, "
                    f"selected={len(selected_clients)}, "
                    f"avg_local_loss={record['avg_local_loss']:.4f}, "
                    f"server_time={record['server_time']:.4f}s, "
                    f"upload_overhead={record['upload_overhead_mb']:.4f}MB"
                )

                if "test_accuracy" in record:
                    msg += (
                        f", test_acc={record['test_accuracy']:.4f}, "
                        f"best_test_acc={record['best_test_acc']:.4f}"
                    )

                print(msg)

        print(f"Best test accuracy: {best_test_acc:.4f}")

        # Structured experiment output directory
        dataset_name = self.config.dataset.lower()
        model_name = getattr(self.config, "model_name", "default_model")
        experiment_name = getattr(self.config, "experiment_name", "experiment")
        seed_name = f"seed{self.config.seed}"

        save_root = getattr(self.config, "save_dir", "./outputs")

        save_dir = os.path.join(
            save_root,
            dataset_name,
            model_name,
            experiment_name,
            seed_name,
        )

        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, "training_history.csv")

        self._save_history_to_csv(history, save_path)

        print(f"Training history saved to: {save_path}")

        return history