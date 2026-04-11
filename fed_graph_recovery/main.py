from fed_graph_recovery.data.datasets import build_client_datasets, build_test_loader
from fed_graph_recovery.fl.server import FederatedServer
from fed_graph_recovery.utils.common import ensure_dir, get_device, set_seed
from fed_graph_recovery.utils.config import default_config
from fed_graph_recovery.utils.io import dataclass_to_json, save_metrics


def main():
    config = default_config()
    set_seed(config.seed)
    ensure_dir(config.save_dir)
    dataclass_to_json(config, f"{config.save_dir}/config.json")

    device = get_device(config.device)
    client_datasets, test_dataset = build_client_datasets(
        dataset_name=config.dataset,
        data_dir=config.data_dir,
        num_clients=config.num_clients,
        samples_per_client=config.samples_per_client,
        iid=config.iid,
        shard_per_client=config.shard_per_client,
        seed=config.seed,
    )
    test_loader = build_test_loader(test_dataset, config.batch_size)

    server = FederatedServer(
        config=config,
        client_datasets=client_datasets,
        test_loader=test_loader,
        device=device,
    )
    history = server.run()
    save_metrics(history, f"{config.save_dir}/history.json")


if __name__ == "__main__":
    main()
