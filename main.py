import argparse
import random
import numpy as np
import torch
import pandas as pd

from config import Config
from models import THDDCNN
from pco_optimizer import PineConeOptimizer
from blockchain import run_blockchain_simulation
from security import simulate_security_metrics
from visualization import save_ai_metrics, save_blockchain_metrics, save_security_metrics

def demo_ai_metrics(num_classes=12, samples=500):
    y_true = np.random.randint(0, num_classes, samples)
    noise = np.random.random(samples) < 0.22
    y_pred = y_true.copy()
    y_pred[noise] = np.random.randint(0, num_classes, noise.sum())

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "avg_inference_latency_sec": random.uniform(0.004, 0.030),
        "model_size_mb": random.uniform(8.0, 35.0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }

def pco_demo_objective(candidate):
    '''
    Simulated fitness:
    Higher score means better accuracy-latency-energy balance.
    Replace this with actual validation accuracy after short training.
    '''
    lr = candidate["learning_rate"]
    dropout = candidate["dropout"]
    dilation = candidate["dilation_rate"]
    batch = candidate["batch_size"]

    accuracy_component = 0.80 + random.uniform(-0.05, 0.08)
    lr_penalty = abs(np.log10(lr) + 3) * 0.03
    dropout_penalty = abs(dropout - 0.3) * 0.10
    dilation_bonus = 0.02 if dilation in [2, 3] else -0.01
    batch_bonus = 0.01 if batch in [16, 32] else -0.01

    return accuracy_component - lr_penalty - dropout_penalty + dilation_bonus + batch_bonus

def run_demo(cfg):
    search_space = {
        "learning_rate": [1e-2, 1e-3, 5e-4, 1e-4],
        "dropout": [0.2, 0.3, 0.4, 0.5],
        "dilation_rate": [1, 2, 3, 4],
        "batch_size": [8, 16, 32]
    }

    pco = PineConeOptimizer(search_space, population_size=8, iterations=4)
    best_candidate, best_score, history = pco.optimize(pco_demo_objective)

    ai_metrics = demo_ai_metrics(cfg.num_classes)
    ai_metrics["pco_best_score"] = best_score
    ai_metrics["pco_best_learning_rate"] = best_candidate["learning_rate"]
    ai_metrics["pco_best_dropout"] = best_candidate["dropout"]
    ai_metrics["pco_best_dilation_rate"] = best_candidate["dilation_rate"]
    ai_metrics["pco_best_batch_size"] = best_candidate["batch_size"]

    blockchain_records, blockchain_summary = run_blockchain_simulation(
        num_nodes=cfg.num_iot_nodes,
        tx_per_round=cfg.transactions_per_round,
        rounds=cfg.consensus_rounds,
        malicious_ratio=cfg.malicious_ratio
    )

    security_metrics = simulate_security_metrics(
        num_trials=300,
        malicious_ratio=cfg.malicious_ratio
    )

    save_ai_metrics(ai_metrics, cfg.output_dir)
    save_blockchain_metrics(blockchain_records, blockchain_summary, cfg.output_dir)
    save_security_metrics(security_metrics, cfg.output_dir)

    print("\n=== AI METRICS ===")
    for k, v in ai_metrics.items():
        if k != "confusion_matrix":
            print(f"{k}: {v}")

    print("\n=== BLOCKCHAIN SUMMARY ===")
    for k, v in blockchain_summary.items():
        print(f"{k}: {v}")

    print("\n=== SECURITY METRICS ===")
    for k, v in security_metrics.items():
        print(f"{k}: {v}")

    print(f"\nOutputs saved to: {cfg.output_dir}")

def run_train(cfg, dataset_path):
    from dataset_utils import create_dataloaders, read_class_names
    from training import train_one_epoch, evaluate_model
    from visualization import save_ai_metrics

    class_names = read_class_names(dataset_path)
    cfg.num_classes = len(class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = create_dataloaders(dataset_path, cfg.image_size, cfg.batch_size)

    model = THDDCNN(
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
        dilation_rate=cfg.dilation_rate
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    for epoch in range(cfg.epochs):
        loss = train_one_epoch(model, loaders["train"], optimizer, device)
        val_metrics = evaluate_model(model, loaders["valid"], device)
        print(f"Epoch {epoch + 1}/{cfg.epochs} | Loss={loss:.4f} | Val Acc={val_metrics['accuracy']:.4f}")

    test_metrics = evaluate_model(model, loaders["test"], device)

    blockchain_records, blockchain_summary = run_blockchain_simulation(
        num_nodes=cfg.num_iot_nodes,
        tx_per_round=cfg.transactions_per_round,
        rounds=cfg.consensus_rounds,
        malicious_ratio=cfg.malicious_ratio
    )

    security_metrics = simulate_security_metrics(
        num_trials=300,
        malicious_ratio=cfg.malicious_ratio
    )

    save_ai_metrics(test_metrics, cfg.output_dir)
    save_blockchain_metrics(blockchain_records, blockchain_summary, cfg.output_dir)
    save_security_metrics(security_metrics, cfg.output_dir)

    torch.save(model.state_dict(), f"{cfg.output_dir}/thddcnn_pco_model.pt")
    print(f"Training complete. Outputs saved to: {cfg.output_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "train"], default="demo")
    parser.add_argument("--dataset_path", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    cfg = Config()
    cfg.epochs = args.epochs
    cfg.output_dir = args.output_dir

    if args.mode == "demo":
        run_demo(cfg)
    else:
        run_train(cfg, args.dataset_path)

if __name__ == "__main__":
    main()
