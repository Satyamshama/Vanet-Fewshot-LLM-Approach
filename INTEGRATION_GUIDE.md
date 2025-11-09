# Integration Guide: Frozen Units + LLM Training

## Overview

This guide explains how units are trained separately on Kaggle and then integrated with the LLM model, with units kept frozen during LLM training.

## Workflow

### Phase 1: Train Units on Kaggle (Separate Notebooks)

1. **Train Traffic Flow Unit** (Kaggle Notebook 1)
   ```python
   from units.traffic_flow import train_traffic_flow_unit
   model = train_traffic_flow_unit()
   # Saves: ./checkpoints/traffic_flow_unit.pth
   ```

2. **Train Congestion Unit** (Kaggle Notebook 2)
   ```python
   from units.congestion import train_congestion_unit
   model = train_congestion_unit()
   # Saves: ./checkpoints/congestion_unit.pth
   ```

3. **Train Anomaly Unit** (Kaggle Notebook 3)
   ```python
   from units.anomaly import train_anomaly_unit
   model = train_anomaly_unit()
   # Saves: ./checkpoints/anomaly_unit.pth
   ```

### Phase 2: Generate Cached Embeddings (Optional but Recommended)

After training units, generate cached embeddings for faster LLM training:

```python
from utils.cache_embeddings import cache_all_embeddings

cache_all_embeddings(
    config_path='configs/config.yaml',
    checkpoint_dir='./checkpoints',  # Where unit checkpoints are saved
    cache_dir='./cache',  # Where to save cached embeddings
    data_path='./data',
    device='cuda'
)
```

This will:
- Load frozen unit models from checkpoints
- Generate embeddings for all data
- Save embeddings to HDF5 files in `./cache/`

### Phase 3: Train LLM (Separate Notebook/Session)

Train the integrated LLM model using cached embeddings:

```python
from train_integrated import train_integrated_model

model = train_integrated_model(
    config_path='configs/config.yaml',
    cache_dir='./cache',  # Where cached embeddings are stored
    checkpoint_dir='./checkpoints',  # Where to save LLM checkpoints
    unit_checkpoint_dir='./checkpoints',  # Where unit checkpoints are (from Kaggle)
    resume_from=None  # Optional: resume from previous checkpoint
)
```

## Key Points

### 1. Units are Frozen

- Units are trained **separately** on Kaggle
- Unit checkpoints are saved and loaded as **frozen models**
- Units are **NOT trained** during LLM training
- Only the LLM part is trained

### 2. Unit Checkpoints

Unit checkpoints are saved in the format:
```python
{
    'model_state_dict': model.state_dict(),
    'epoch': epoch,
    'val_loss': val_loss
}
```

Saved as:
- `./checkpoints/traffic_flow_unit.pth`
- `./checkpoints/congestion_unit.pth`
- `./checkpoints/anomaly_unit.pth`

### 3. Frozen Units Utility

The `utils/frozen_units.py` module provides:
- `FrozenUnits`: Container for frozen unit models
- `load_frozen_units()`: Load units from checkpoints and freeze them

Usage:
```python
from utils.frozen_units import load_frozen_units

frozen_units = load_frozen_units(
    checkpoint_dir='./checkpoints',
    config_path='configs/config.yaml'
)

# Get embedding from frozen unit
embedding = frozen_units.get_embedding(x, task_name='traffic_flow')
```

### 4. LLM Training

During LLM training:
- Units are loaded and frozen (for verification)
- Cached embeddings are used (no unit forward pass during training)
- Only LLM parameters are trained
- Unit checkpoints are included in integrated checkpoint (for reference)

### 5. Integrated Checkpoint Format

The integrated checkpoint includes:
```python
{
    'units': {
        'traffic': unit_state_dict,  # From Kaggle training
        'congestion': unit_state_dict,  # From Kaggle training
        'anomaly': unit_state_dict  # From Kaggle training
    },
    'llm': llm_state_dict,  # Trained during integration
    'task_heads': heads_state_dict,  # Part of LLM model
    'epoch': epoch,
    'metrics': {'val_loss': X, 'val_acc': Y}
}
```

## File Structure

```
project_root/
├── units/
│   ├── traffic_flow.py    # Train on Kaggle → saves checkpoint
│   ├── congestion.py      # Train on Kaggle → saves checkpoint
│   └── anomaly.py         # Train on Kaggle → saves checkpoint
├── utils/
│   ├── frozen_units.py   # Load frozen units from checkpoints
│   └── cache_embeddings.py # Generate cached embeddings
├── llm_integration/
│   ├── aggregate_model.py # LLM model (no units)
│   └── train_llm.py        # Train LLM (uses frozen units)
└── train_integrated.py     # Main script for LLM training
```

## Verification

The training script verifies:
1. Unit checkpoints exist (from Kaggle training)
2. Units are loaded and frozen
3. Only LLM parameters are trainable
4. Cached embeddings are available

## Notes

- Units are **completely separate** from the LLM model
- Units are **never trained** during LLM training
- Unit checkpoints are **only loaded** for embedding generation
- Cached embeddings **bypass** unit forward passes during training
- This design allows units to be trained on Kaggle and LLM to be trained separately

