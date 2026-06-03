from dataclasses import dataclass

@dataclass
class Config:
    num_classes: int = 12
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 1e-3
    dropout: float = 0.30
    dilation_rate: int = 2
    device: str = "cpu"
    output_dir: str = "outputs"

    # Blockchain simulation
    num_iot_nodes: int = 20
    transactions_per_round: int = 50
    consensus_rounds: int = 10
    malicious_ratio: float = 0.20
