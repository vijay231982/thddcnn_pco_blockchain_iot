import time
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))

@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    latencies = []

    for x, y in loader:
        x = x.to(device)
        start = time.time()
        logits = model(x)
        latency = (time.time() - start) / max(1, x.shape[0])
        pred = logits.argmax(dim=1).cpu().numpy().tolist()

        y_true.extend(y.numpy().tolist())
        y_pred.extend(pred)
        latencies.append(latency)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred) if y_true else 0,
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0,
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0,
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0) if y_true else 0,
        "avg_inference_latency_sec": sum(latencies) / max(1, len(latencies)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist() if y_true else []
    }
    return metrics
