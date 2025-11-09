# Commands and Usage Guide

This document provides commands and instructions for running and working with the VANET Few-Shot LLM Approach codebase.

## Table of Contents

1. [Setup](#setup)
2. [Phase 1: Train Units on Kaggle](#phase-1-train-units-on-kaggle)
3. [Phase 2: Generate Cached Embeddings](#phase-2-generate-cached-embeddings)
4. [Phase 3: Train Integrated LLM](#phase-3-train-integrated-llm)
5. [Evaluation](#evaluation)
6. [Inference](#inference)
7. [Configuration](#configuration)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data Directories

```bash
mkdir -p data checkpoints cache logs
```

### 3. Configure Settings

Edit `configs/config.yaml` to adjust:
- Dataset paths
- Training hyperparameters
- Model architecture settings
- Device configuration

## Phase 1: Train Units on Kaggle

**Note:** Units should be trained separately on Kaggle in different notebook sessions.

### Option A: Train Individual Units (Recommended for Kaggle)

#### Traffic Flow Unit (Kaggle Notebook 1)

```python
# In Kaggle notebook
from units.traffic_flow import train_traffic_flow_unit

model = train_traffic_flow_unit(
    config_path='configs/config.yaml',
    data_path='./data',
    checkpoint_dir='./checkpoints'
)
# Saves: ./checkpoints/traffic_flow_unit.pth
```

#### Congestion Unit (Kaggle Notebook 2)

```python
# In Kaggle notebook
from units.congestion import train_congestion_unit

model = train_congestion_unit(
    config_path='configs/config.yaml',
    data_path='./data',
    checkpoint_dir='./checkpoints'
)
# Saves: ./checkpoints/congestion_unit.pth
```

#### Anomaly Unit (Kaggle Notebook 3)

```python
# In Kaggle notebook
from units.anomaly import train_anomaly_unit

model = train_anomaly_unit(
    config_path='configs/config.yaml',
    data_path='./data',
    checkpoint_dir='./checkpoints'
)
# Saves: ./checkpoints/anomaly_unit.pth
```

### Option B: Train All Units Sequentially

```python
# In Kaggle notebook (if running all units in one session)
from train_units import train_all_units

models = train_all_units(
    config_path='configs/config.yaml',
    data_path='./data',
    checkpoint_dir='./checkpoints'
)
```

**Expected Output:**
- `./checkpoints/traffic_flow_unit.pth`
- `./checkpoints/congestion_unit.pth`
- `./checkpoints/anomaly_unit.pth`

## Phase 2: Generate Cached Embeddings

After training units, generate cached embeddings for faster LLM training.

### Generate Cached Embeddings

```python
# In Kaggle notebook or local environment
from utils.cache_embeddings import cache_all_embeddings

cache_all_embeddings(
    config_path='configs/config.yaml',
    checkpoint_dir='./checkpoints',  # Where unit checkpoints are saved
    cache_dir='./cache',  # Where to save cached embeddings
    data_path='./data',
    device='cuda'
)
```

**Expected Output:**
- `./cache/traffic_flow_embeddings.h5`
- `./cache/congestion_embeddings.h5`
- `./cache/anomaly_embeddings.h5`

**Note:** This step is optional but highly recommended. If skipped, embeddings will be generated on-the-fly during LLM training (slower).

## Phase 3: Train Integrated LLM

Train the integrated LLM model using cached embeddings.

### Train Integrated Model

```python
# In Kaggle notebook or local environment
from train_integrated import train_integrated_model

model = train_integrated_model(
    config_path='configs/config.yaml',
    cache_dir='./cache',  # Where cached embeddings are stored
    checkpoint_dir='./checkpoints',  # Where to save LLM checkpoints
    unit_checkpoint_dir='./checkpoints',  # Where unit checkpoints are (from Kaggle)
    resume_from=None  # Optional: resume from previous checkpoint
)
```

**Expected Output:**
- `./checkpoints/integrated_model_epoch_1.pth`
- `./checkpoints/integrated_model_epoch_2.pth`
- `./checkpoints/integrated_model_epoch_3.pth`
- `./checkpoints/integrated_model_epoch_4.pth`

### Resume Training

```python
# Resume from a specific checkpoint
model = train_integrated_model(
    config_path='configs/config.yaml',
    cache_dir='./cache',
    checkpoint_dir='./checkpoints',
    unit_checkpoint_dir='./checkpoints',
    resume_from='./checkpoints/integrated_model_epoch_2.pth'
)
```

## Evaluation

Evaluate both unit-only and integrated models.

### Run Evaluation

```python
# In Kaggle notebook or local environment
from evaluate import evaluate_all

results = evaluate_all(
    config_path='configs/config.yaml',
    checkpoint_dir='./checkpoints',
    data_path='./data'
)
```

**Expected Output:**
- Comparison table showing:
  - Unit-only performance (MAE for traffic, Accuracy for congestion, F1 for anomaly)
  - Integrated model performance
  - Improvement percentage

### Evaluate Individual Unit

```python
from units.traffic_flow import TrafficFlowModel, TrafficFlowDataset
from utils.checkpoints import load_checkpoint
import torch

# Load model
checkpoint = load_checkpoint('./checkpoints/traffic_flow_unit.pth')
model = TrafficFlowModel(...)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Evaluate on test set
# ... (implement evaluation logic)
```

## Inference

Use the integrated model for inference on new data.

### Run Inference Demo

```python
# In Kaggle notebook or local environment
from inference import demo_inference

demo_inference(
    config_path='configs/config.yaml',
    checkpoint_dir='./checkpoints',
    unit_checkpoint_dir='./checkpoints',
    device='cuda'
)
```

### Custom Inference

```python
from inference import load_inference_model, infer_task

# Load model and frozen units
model, frozen_units = load_inference_model(
    checkpoint_path='./checkpoints/integrated_model_epoch_4.pth',
    config_path='configs/config.yaml',
    unit_checkpoint_dir='./checkpoints',
    device='cuda'
)

# Infer on traffic flow
traffic_input = torch.randn(1, 6, 325)  # (batch, lookback_window, input_dim)
traffic_output = infer_task(model, frozen_units, traffic_input, 'traffic_flow', 'cuda')

# Infer on congestion
congestion_input = torch.randn(1, 1, 4, 32, 32)  # (batch, C, T, H, W)
congestion_output = infer_task(model, frozen_units, congestion_input, 'congestion', 'cuda')

# Infer on anomaly
anomaly_input = torch.randn(1, 30, 4)  # (batch, sequence_length, input_dim)
anomaly_output = infer_task(model, frozen_units, anomaly_input, 'anomaly', 'cuda')
```

## Configuration

### Edit Configuration File

Edit `configs/config.yaml` to adjust:

#### Unit Training Settings

```yaml
units:
  traffic_flow:
    dataset: "PEMS-BAY"  # or "METR-LA"
    data_percent: 10
    batch_size: 64
    epochs: 20
    learning_rate: 0.001
    # ... other settings
```

#### LLM Training Settings

```yaml
llm:
  epochs: 4
  batch_size: 4
  gradient_accumulation_steps: 8
  learning_rate: 5e-5
  use_lora: true
  lora_rank: 16
  use_4bit_quantization: true
  use_fp16: true
  # ... other settings
```

### Environment Variables

```bash
# Set device
export CUDA_VISIBLE_DEVICES=0

# Set paths
export DATA_DIR=./data
export CHECKPOINT_DIR=./checkpoints
export CACHE_DIR=./cache
```

## Command-Line Usage (Alternative)

### Train Units

```bash
python train_units.py \
    --config configs/config.yaml \
    --data_path ./data \
    --checkpoint_dir ./checkpoints
```

### Train Integrated Model

```bash
python train_integrated.py \
    --config configs/config.yaml \
    --cache_dir ./cache \
    --checkpoint_dir ./checkpoints \
    --unit_checkpoint_dir ./checkpoints
```

### Evaluate

```bash
python evaluate.py \
    --config configs/config.yaml \
    --checkpoint_dir ./checkpoints \
    --data_path ./data
```

### Inference

```bash
python inference.py \
    --config configs/config.yaml \
    --checkpoint_dir ./checkpoints \
    --unit_checkpoint_dir ./checkpoints
```

## Kaggle-Specific Instructions

### Upload Code to Kaggle

1. Create a new Kaggle dataset with your code
2. Upload `units/`, `llm_integration/`, `utils/`, `configs/` directories
3. Upload `train_units.py`, `train_integrated.py`, `evaluate.py`, `inference.py`
4. Upload `requirements.txt`

### Kaggle Notebook Setup

```python
# Install dependencies
!pip install -q -r requirements.txt

# Import code
import sys
sys.path.append('/kaggle/input/your-dataset-name')

# Run training
from train_units import train_all_units
models = train_all_units()
```

### Save Checkpoints to Kaggle Dataset

```python
# After training, save checkpoints
import shutil
shutil.make_archive('checkpoints', 'zip', './checkpoints')
```

### Load Checkpoints from Kaggle Dataset

```python
# In another notebook
import zipfile
with zipfile.ZipFile('/kaggle/input/checkpoints/checkpoints.zip', 'r') as zip_ref:
    zip_ref.extractall('./checkpoints')
```

## Troubleshooting

### Out of Memory (OOM)

1. Reduce batch size in `configs/config.yaml`
2. Enable 4-bit quantization: `use_4bit_quantization: true`
3. Reduce LoRA rank: `lora_rank: 8`
4. Use gradient checkpointing (if needed)

### Slow Training

1. Use cached embeddings (Phase 2)
2. Reduce number of workers: `num_workers: 2`
3. Use FP16 mixed precision: `use_fp16: true`
4. Increase batch size (if memory allows)

### Checkpoint Not Found

1. Verify checkpoint directory path
2. Check checkpoint file names match expected format
3. Ensure units are trained before LLM training

### Import Errors

1. Verify all dependencies are installed: `pip install -r requirements.txt`
2. Check Python path includes project root
3. Verify all `__init__.py` files exist

## Quick Reference

| Task | Command | Output |
|------|---------|--------|
| Train Traffic Unit | `from units.traffic_flow import train_traffic_flow_unit` | `traffic_flow_unit.pth` |
| Train Congestion Unit | `from units.congestion import train_congestion_unit` | `congestion_unit.pth` |
| Train Anomaly Unit | `from units.anomaly import train_anomaly_unit` | `anomaly_unit.pth` |
| Cache Embeddings | `from utils.cache_embeddings import cache_all_embeddings` | `*.h5` files |
| Train LLM | `from train_integrated import train_integrated_model` | `integrated_model_epoch_*.pth` |
| Evaluate | `from evaluate import evaluate_all` | Metrics table |
| Inference | `from inference import demo_inference` | Predictions |

## Next Steps

1. Train units on Kaggle (Phase 1)
2. Generate cached embeddings (Phase 2)
3. Train integrated LLM (Phase 3)
4. Evaluate models
5. Run inference on new data

For detailed architecture information, see `INTEGRATION_GUIDE.md`.

