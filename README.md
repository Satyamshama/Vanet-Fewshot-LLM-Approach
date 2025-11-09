# VANET Few-Shot LLM Approach

A simplified implementation of a few-shot learning approach for VANET (Vehicular Ad-hoc Network) tasks using Large Language Models (LLMs).

## Overview

This project implements a multi-task learning framework that combines specialized unit models with an integrated LLM for traffic flow forecasting, congestion prediction, and anomaly detection.

## Architecture

### Unit Models

Three specialized units are trained separately:

1. **Traffic Flow Forecasting Unit**
   - Architecture: 2-layer bidirectional GRU with 128 hidden units
   - Input: Flattened spatiotemporal vectors
   - Output: 128-dimensional embedding
   - Dataset: PEMS-BAY or METR-LA

2. **Congestion Forecasting Unit**
   - Architecture: 3-layer CNN + LSTM
   - Input: 32×32 grid sequences
   - Output: 128-dimensional embedding
   - Dataset: TaxiBJ or Traffic4Cast

3. **Anomaly Detection Unit**
   - Architecture: Autoencoder with classification head
   - Input: Fixed-length sequences (30 timesteps)
   - Output: 128-dimensional embedding
   - Dataset: NGSIM

### Integrated LLM Model

- **Bottom Layers (1-4)**: TinyLlama layers 0-3 (2048-dim)
- **Top Layers (5-12)**: Phi-3-Mini layers 0-7 (3072-dim)
- **Projection**: Linear(2048, 3072) + LayerNorm
- **Task Heads**: Task-specific output heads for each task

### Key Features

- **Frozen Units**: Units are trained separately on Kaggle and kept frozen during LLM training
- **Cached Embeddings**: Pre-computed unit embeddings for faster LLM training
- **LoRA Fine-tuning**: Efficient fine-tuning using LoRA (rank=16)
- **4-bit Quantization**: Optional 4-bit quantization for memory efficiency
- **Mixed Precision**: FP16 mixed precision training

## Directory Structure

```
project_root/
├── units/
│   ├── traffic_flow.py       # Traffic flow unit (model + dataset + train)
│   ├── congestion.py          # Congestion unit (model + dataset + train)
│   └── anomaly.py             # Anomaly unit (model + dataset + train)
├── llm_integration/
│   ├── aggregate_model.py     # Integrated LLM model
│   └── train_llm.py           # LLM training script
├── utils/
│   ├── metrics.py             # Evaluation metrics
│   ├── checkpoints.py         # Checkpoint utilities
│   ├── frozen_units.py        # Frozen unit loading
│   └── cache_embeddings.py    # Embedding caching
├── configs/
│   └── config.yaml            # Configuration file
├── train_units.py             # Train all units
├── train_integrated.py         # Train integrated LLM
├── evaluate.py                # Evaluation script
├── inference.py                # Inference script
├── commands.md                 # Commands and usage guide
└── requirements.txt            # Dependencies
```

## Training Procedure

### Phase 1: Train Units (Days 1-3)

Train each unit separately on Kaggle:

1. **Traffic Flow Unit** (Day 1)
   - Train for 15-20 epochs
   - Saves: `traffic_flow_unit.pth`

2. **Congestion Unit** (Day 2)
   - Train for 15-20 epochs
   - Saves: `congestion_unit.pth`

3. **Anomaly Unit** (Day 2-3)
   - Train autoencoder (10 epochs) + classifier (10 epochs)
   - Saves: `anomaly_unit.pth`

### Phase 2: Generate Cached Embeddings (Day 3)

After training units, generate cached embeddings:

- Load frozen units from checkpoints
- Generate embeddings for all data
- Save to HDF5 format

### Phase 3: Train Integrated LLM (Days 4-6)

Train the integrated LLM model:

- Load frozen units (for verification)
- Use cached embeddings (no unit forward pass)
- Train LLM for 3-4 epochs
- Saves: `integrated_model_epoch_{1-4}.pth`

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Units (on Kaggle)

```python
# In Kaggle notebook
from units.traffic_flow import train_traffic_flow_unit
model = train_traffic_flow_unit()
```

### 3. Generate Cached Embeddings

```python
from utils.cache_embeddings import cache_all_embeddings
cache_all_embeddings()
```

### 4. Train Integrated LLM

```python
from train_integrated import train_integrated_model
model = train_integrated_model()
```

### 5. Evaluate

```python
from evaluate import evaluate_all
results = evaluate_all()
```

### 6. Inference

```python
from inference import demo_inference
demo_inference()
```

## Configuration

Edit `configs/config.yaml` to adjust:

- Dataset paths and percentages
- Training hyperparameters (batch size, epochs, learning rate)
- Model architecture settings
- LLM training configuration (LoRA rank, quantization, etc.)

## Evaluation Metrics

- **Traffic Flow**: MAE (Mean Absolute Error)
- **Congestion**: Accuracy
- **Anomaly**: F1-score

Unified Score:
```
Overall_Score = (1 - normalized_MAE + Accuracy + F1) / 3
```

## Results Format

Evaluation produces a comparison table:

| Task | Unit-Only | Integrated | Improvement |
|------|-----------|------------|-------------|
| Traffic Flow | MAE | MAE | % |
| Congestion | Accuracy | Accuracy | % |
| Anomaly | F1-score | F1-score | % |

## Key Implementation Details

### Frozen Units

- Units are trained separately on Kaggle
- Unit checkpoints are loaded as frozen models
- Units are NOT trained during LLM training
- Only LLM parameters are trainable

### Cached Embeddings

- Embeddings are pre-computed using frozen units
- Saved in HDF5 format for fast loading
- Bypasses unit forward passes during LLM training

### LoRA Fine-tuning

- LoRA (rank=16) applied only to Phi-3-Mini layers
- Reduces trainable parameters by ~95%
- Faster training, less memory

### 4-bit Quantization

- Optional 4-bit quantization using bitsandbytes
- Reduces memory usage significantly
- Enabled via `use_4bit_quantization: true` in config

## Deliverables

1. ✅ Three trained unit models with checkpoints
2. ✅ Integrated LLM model with checkpoint
3. ✅ Evaluation script with metrics comparison
4. ✅ README documenting architecture, training procedure, results
5. ✅ Simple inference script demonstrating task routing

## Usage Guide

For detailed commands and usage instructions, see [commands.md](commands.md).

For integration details, see [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md).

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- PEFT 0.5+
- bitsandbytes 0.41+ (for 4-bit quantization)
- Other dependencies in `requirements.txt`

## Notes

- This is a proof-of-concept implementation
- Focus on functional implementation over production-ready code
- Few-shot learning is deferred for future work
- Designed for 1-week timeline with aggressive simplification

## License

[Add your license here]

## Citation

[Add citation information here]

