from fed_graph_recovery.models.cnn import CIFAR10CNN, MNISTCNN, BiggerMNISTCNN


def build_model(dataset: str, model_name: str):
    dataset = dataset.lower()
    model_name = model_name.lower()

    if dataset in ["mnist", "fashionmnist"]:
        if model_name == "mnistcnn":
            return MNISTCNN()
        if model_name == "bigger_mnistcnn":
            return BiggerMNISTCNN()

    if dataset == "cifar10":
        if model_name == "cifar10cnn":
            return CIFAR10CNN()

    raise ValueError(f"Unsupported combination: dataset={dataset}, model_name={model_name}")