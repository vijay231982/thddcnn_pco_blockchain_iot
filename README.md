# THDDCNN-PCO Blockchain IoT Military Asset Framework

This project implements a Python-based research prototype for:

- Triple-Branch Hybrid Deep Dilated CNN (THDDCNN)
- Pine Cone Optimization inspired hyperparameter tuning
- Proof-of-Benefit blockchain consensus
- Trust-based IoT node validation
- AI metrics, blockchain metrics, and security metrics generation

## Dataset

Expected dataset format:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

This matches the YOLOv8-format Military Assets Dataset from Kaggle.

## Install

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib pillow pyyaml tqdm
```

## Run Demo Simulation

```bash
python main.py --mode demo
```

## Run With Dataset

```bash
python main.py --mode train --dataset_path ./dataset --epochs 5
```

## Outputs

```text
outputs/
├── ai_metrics.csv
├── blockchain_metrics.csv
├── security_metrics.csv
├── confusion_matrix.png
├── ai_metrics_plot.png
├── blockchain_metrics_plot.png
└── security_metrics_plot.png
```
