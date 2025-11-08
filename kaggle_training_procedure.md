# Kaggle Training Procedure
## Step-by-Step Guide for Training Hybrid Multi-LLM Traffic Forecasting Model on Kaggle

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Kaggle Setup](#kaggle-setup)
3. [Dataset Preparation](#dataset-preparation)
4. [Kaggle Notebook Setup](#kaggle-notebook-setup)
5. [Training Phases](#training-phases)
6. [Model Saving and Download](#model-saving-and-download)
7. [Monitoring and Logging](#monitoring-and-logging)
8. [Troubleshooting](#troubleshooting)
9. [Best Practices](#best-practices)

## Prerequisites

### Required Accounts
- Kaggle account (sign up at https://www.kaggle.com)
- GitHub account (optional, for code versioning)

### Required Knowledge
- Basic Python programming
- Understanding of PyTorch and deep learning
- Familiarity with Kaggle notebooks

### System Requirements
- Internet connection
- Web browser (Chrome, Firefox, or Edge recommended)

## Kaggle Setup

### 1. Create Kaggle Account
1. Go to https://www.kaggle.com
2. Sign up for a free account
3. Verify your email address

### 2. Enable GPU Access
1. Go to your Kaggle profile settings
2. Enable GPU access (free tier: 30 hours/week)
3. Verify GPU quota in "Settings" → "Accelerator"

### 3. Install Kaggle API (Optional, for local setup)
```bash
pip install kaggle
```

### 4. Setup Kaggle API Credentials
1. Go to your Kaggle account settings
2. Scroll to "API" section
3. Click "Create New Token" to download `kaggle.json`
4. Place `kaggle.json` in `~/.kaggle/` directory (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)
5. Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

## Dataset Preparation

### 1. Prepare Datasets
Prepare your datasets in the following formats:

#### PEMS-Bay Dataset
- Format: NumPy array (.npy) or CSV
- Shape: [num_samples, num_sensors, features]
- Features: speed, flow, occupancy
- Save as: `pems_bay.npy`

#### METR-LA Dataset
- Format: NumPy array (.npy) or CSV
- Shape: [num_samples, num_sensors, features]
- Features: speed, flow, occupancy
- Save as: `metr_la.npy`

#### TaxiBJ Dataset
- Format: NumPy array (.npy)
- Shape: [num_samples, height, width, channels]
- Channels: inflow, outflow, traffic density
- Save as: `taxibj.npy`

#### Traffic4Cast Dataset
- Format: NumPy array (.npy)
- Shape: [num_samples, height, width, channels]
- Channels: traffic density
- Save as: `traffic4cast.npy`

#### NGSIM Dataset
- Format: NumPy array (.npy) or CSV
- Shape: [num_samples, features]
- Features: speed, acceleration, lane changes, spacing
- Labels: binary anomaly labels
- Save as: `ngsim.npy` and `ngsim_labels.npy`

### 2. Create Dataset on Kaggle
1. Go to https://www.kaggle.com/datasets
2. Click "New Dataset"
3. Upload your dataset files
4. Fill in dataset metadata:
   - Title: "Traffic Forecasting Datasets"
   - Description: "Multi-task traffic forecasting datasets (PEMS-Bay, METR-LA, TaxiBJ, Traffic4Cast, NGSIM)"
5. Set visibility (Private recommended for your datasets)
6. Click "Create"

### 3. Add Dataset to Notebook
1. In your Kaggle notebook, click "+ Add Data"
2. Search for your dataset
3. Click "Add" to attach dataset to notebook

## Kaggle Notebook Setup

### 1. Create New Notebook
1. Go to https://www.kaggle.com/code
2. Click "New Notebook"
3. Select "Notebook" type
4. Choose GPU accelerator (P100 or T4)
5. Enable Internet access (for downloading pre-trained models)

### 2. Install Dependencies
Add this cell at the beginning of your notebook:

```python
# Install required packages
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
!pip install -q transformers accelerate
!pip install -q scikit-learn pandas numpy tqdm
```

### 3. Setup Project Structure
```python
# Create directory structure
import os
os.makedirs('model', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)
os.makedirs('logs', exist_ok=True)

# Verify GPU availability
import torch
print(f"GPU Available: {torch.cuda.is_available()}")
print(f"GPU Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB" if torch.cuda.is_available() else "N/A")
```

### 4. Upload Code Files
Upload your code files to the notebook:

```python
# Upload traffic_forecaster.py
# Upload data_utils.py
# Upload train.py
# Upload export.py

# You can either:
# 1. Use the file upload feature in Kaggle notebook
# 2. Clone from GitHub repository
# 3. Copy-paste code directly into notebook cells
```

### 5. Clone from GitHub (Recommended)
```python
# Clone your repository
!git clone https://github.com/yourusername/vanet-traffic-forecasting.git
%cd vanet-traffic-forecasting

# Or upload files directly
# Use Kaggle's file upload feature to upload your Python files
```

### 6. Setup Dataset Paths
```python
# Set dataset paths (Kaggle datasets are in /kaggle/input/)
import os

DATA_DIR = "/kaggle/input/your-dataset-name"
MODEL_DIR = "/kaggle/working/model"
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
LOGS_DIR = "/kaggle/working/logs"

# Verify datasets exist
datasets = ['pems_bay.npy', 'metr_la.npy', 'taxibj.npy', 'traffic4cast.npy', 'ngsim.npy']
for dataset in datasets:
    path = os.path.join(DATA_DIR, dataset)
    if os.path.exists(path):
        print(f"✓ Found: {dataset}")
    else:
        print(f"✗ Missing: {dataset}")
```

## Training Phases

### Phase 1: Layer Extraction

#### Step 1: Run Layer Extraction
```python
# Phase 1: Layer Extraction
import sys
sys.path.append('/kaggle/working')

from src.llm.train import phase1_layer_extraction

# Extract and freeze layers
model = phase1_layer_extraction(
    output_dir=MODEL_DIR,
    device='cuda'
)

print("Phase 1 Complete! Model initialization saved.")
```

#### Expected Output
```
==================================================
Phase 1: Layer Extraction
==================================================
Loading pre-trained models...
Loading TinyLlama...
Loading DistilBERT...
Loading Phi-3-Mini...
Layer extraction complete!
Layer extraction complete! Model saved to /kaggle/working/model/model_init.pth
```

#### Duration
- Estimated: 20-30 minutes
- Actual time depends on internet speed for downloading models

### Phase 2: Fusion Module Training

#### Step 1: Configure Training Parameters
```python
# Training configuration
TRAIN_CONFIG = {
    'model_dir': MODEL_DIR,
    'data_dir': DATA_DIR,
    'output_dir': MODEL_DIR,
    'batch_size': 32,  # Reduce to 16 or 8 if OOM
    'learning_rate': 3e-4,
    'epochs': 50,
    'weight_decay': 0.01,
    'use_fp16': True,
    'gradient_accumulation_steps': 4,
    'save_every': 5,
    'device': 'cuda',
    'use_gradient_checkpointing': False,  # Enable if OOM
    'dynamic_batch_size': True,
    'warmup_steps': 500
}
```

#### Step 2: Run Training
```python
# Phase 2: Fusion Module Training
from src.llm.train import phase2_training

# Start training
model = phase2_training(
    model_dir=TRAIN_CONFIG['model_dir'],
    data_dir=TRAIN_CONFIG['data_dir'],
    output_dir=TRAIN_CONFIG['output_dir'],
    batch_size=TRAIN_CONFIG['batch_size'],
    learning_rate=TRAIN_CONFIG['learning_rate'],
    epochs=TRAIN_CONFIG['epochs'],
    weight_decay=TRAIN_CONFIG['weight_decay'],
    use_fp16=TRAIN_CONFIG['use_fp16'],
    gradient_accumulation_steps=TRAIN_CONFIG['gradient_accumulation_steps'],
    save_every=TRAIN_CONFIG['save_every'],
    device=TRAIN_CONFIG['device'],
    use_gradient_checkpointing=TRAIN_CONFIG['use_gradient_checkpointing'],
    dynamic_batch_size=TRAIN_CONFIG['dynamic_batch_size'],
    warmup_steps=TRAIN_CONFIG['warmup_steps']
)

print("Phase 2 Complete! Model trained and saved.")
```

#### Expected Output
```
==================================================
Phase 2: Fusion Module Training
==================================================
Loading datasets...
GPU Memory - Allocated: 2.34GB, Reserved: 2.50GB
Epoch 1/50: 100%|██████████| 500/500 [15:23<00:00, loss=2.345, flow=0.94, cong=0.82, anom=0.58]
Epoch 1/50 - Train Loss: 2.345 - Val Loss: 2.123 - LR: 0.000300
...
Training complete!
Best model saved to /kaggle/working/model/traffic_forecaster.pth
```

#### Duration
- Estimated: 5-7 hours (depending on GPU and dataset size)
- Monitor progress through progress bars and logs

#### Monitoring Training
```python
# Monitor GPU usage
import torch

def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

# Check periodically
print_gpu_memory()
```

### Phase 3: Few-Shot Task Adaptation (Optional)

#### Step 1: Prepare Few-Shot Data
```python
# Prepare few-shot data (5-10 examples per class)
FEW_SHOT_DATA_DIR = "/kaggle/input/few-shot-data"
```

#### Step 2: Run Few-Shot Adaptation
```python
# Phase 3: Few-Shot Task Adaptation
from src.llm.train import phase3_few_shot

# Adapt to new traffic patterns
model = phase3_few_shot(
    model_path=f"{MODEL_DIR}/traffic_forecaster.pth",
    few_shot_data=FEW_SHOT_DATA_DIR,
    output_dir=MODEL_DIR,
    learning_rate=1e-4,
    epochs=15,
    early_stopping_patience=5,
    device='cuda'
)

print("Phase 3 Complete! Few-shot adaptation saved.")
```

#### Duration
- Estimated: 1-2 hours per task

### Phase 4: Evaluation

#### Step 1: Run Evaluation
```python
# Phase 4: Evaluation
from src.llm.train import phase4_evaluation

# Evaluate on test sets
results = phase4_evaluation(
    model_path=f"{MODEL_DIR}/traffic_forecaster.pth",
    data_dir=DATA_DIR,
    output_dir=MODEL_DIR,
    device='cuda'
)

# Print results
import json
print(json.dumps(results, indent=2))
```

#### Expected Output
```
==================================================
Phase 4: Evaluation
==================================================
Evaluating Flow Prediction...
pems_bay - MAE: 4.5234 km/h, RMSE: 6.1234 km/h
metr_la - MAE: 4.3456 km/h, RMSE: 5.9876 km/h

Evaluating Congestion Classification...
taxibj - Accuracy: 0.7823, F1-Score: 0.7654
traffic4cast - Accuracy: 0.7543, F1-Score: 0.7432

Evaluating Anomaly Detection...
NGSIM - Accuracy: 0.8234, AUC-ROC: 0.8456, PR-AUC: 0.8123

Evaluation results saved to /kaggle/working/model/evaluation_results.json
```

## Model Saving and Download

### 1. Save Final Model
```python
# Model is automatically saved during training
# Final model: /kaggle/working/model/traffic_forecaster.pth
# Checkpoints: /kaggle/working/checkpoints/checkpoint_epoch_*.pth

import os
print("Model files:")
for file in os.listdir(MODEL_DIR):
    if file.endswith('.pth'):
        size = os.path.getsize(os.path.join(MODEL_DIR, file)) / 1024**2
        print(f"  {file}: {size:.2f} MB")
```

### 2. Export Model (Optional)
```python
# Export to ONNX
from src.llm.export import export_to_onnx

export_to_onnx(
    model_path=f"{MODEL_DIR}/traffic_forecaster.pth",
    output_path=f"{MODEL_DIR}/traffic_forecaster.onnx",
    input_shape=(1, 12, 512)
)

# Quantize to FP16
from src.llm.export import quantize_model

quantize_model(
    model_path=f"{MODEL_DIR}/traffic_forecaster.pth",
    output_path=f"{MODEL_DIR}/traffic_forecaster_fp16.pth"
)
```

### 3. Download Model from Kaggle
1. Go to your notebook's output files
2. Navigate to `/kaggle/working/model/`
3. Download `traffic_forecaster.pth`
4. Download `evaluation_results.json`
5. (Optional) Download ONNX model and quantized model

### 4. Save to Kaggle Dataset (Recommended)
```python
# Create output dataset for model weights
# This allows you to easily reuse the model in other notebooks

# Method 1: Use Kaggle API
!kaggle datasets create -p /kaggle/working/model -r zip

# Method 2: Manual download via Kaggle UI
# 1. Go to notebook output files
# 2. Select model files
# 3. Click "Download" or "Add to Dataset"
```

## Monitoring and Logging

### 1. Enable Logging
```python
# Setup logging
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'{LOGS_DIR}/training.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
```

### 2. Monitor Training Progress
```python
# Monitor training metrics
import matplotlib.pyplot as plt
import json

# Load training logs (if saved)
def plot_training_metrics(log_file):
    # Parse logs and plot
    # This is a placeholder - implement based on your logging format
    pass
```

### 3. Track GPU Usage
```python
# Monitor GPU usage during training
!nvidia-smi

# Or use Python
import torch
print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
```

## Troubleshooting

### Issue 1: GPU Out of Memory (OOM)
**Symptoms**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Reduce batch size:
   ```python
   batch_size = 16  # or 8
   ```
2. Enable gradient checkpointing:
   ```python
   use_gradient_checkpointing = True
   ```
3. Reduce sequence length:
   ```python
   seq_len = 8  # instead of 12
   ```
4. Use FP16 mixed precision (already enabled):
   ```python
   use_fp16 = True
   ```

### Issue 2: Slow Training
**Symptoms**: Training takes longer than expected

**Solutions**:
1. Check GPU utilization:
   ```python
   !nvidia-smi
   ```
2. Increase batch size (if memory allows):
   ```python
   batch_size = 64
   ```
3. Reduce gradient accumulation steps:
   ```python
   gradient_accumulation_steps = 2
   ```

### Issue 3: Model Not Converging
**Symptoms**: Loss not decreasing or increasing

**Solutions**:
1. Lower learning rate:
   ```python
   learning_rate = 1e-4
   ```
2. Increase warmup steps:
   ```python
   warmup_steps = 1000
   ```
3. Check data normalization
4. Increase gradient clipping:
   ```python
   max_norm = 0.5  # in train.py
   ```

### Issue 4: Pre-trained Models Not Loading
**Symptoms**: `Warning: Could not load TinyLlama/DistilBERT/Phi-3`

**Solutions**:
1. Enable Internet access in notebook settings
2. Check Hugging Face access:
   ```python
   !pip install -q huggingface_hub
   ```
3. Use alternative model loading:
   ```python
   load_pretrained_layers = False  # Use dummy layers
   ```

### Issue 5: Dataset Not Found
**Symptoms**: `FileNotFoundError: dataset not found`

**Solutions**:
1. Verify dataset path:
   ```python
   import os
   print(os.listdir(DATA_DIR))
   ```
2. Check dataset attachment in notebook
3. Verify dataset file names match expected names

### Issue 6: Training Interrupted
**Symptoms**: Notebook session expired or interrupted

**Solutions**:
1. Save checkpoints regularly (already implemented)
2. Resume from checkpoint:
   ```python
   # Modify train.py to support resume
   resume_from = f"{CHECKPOINT_DIR}/checkpoint_epoch_25.pth"
   ```
3. Use Kaggle's session persistence (save notebook state)

## Best Practices

### 1. Resource Management
- **GPU Hours**: Monitor GPU usage to stay within free tier limits (30 hours/week)
- **Session Time**: Kaggle sessions expire after 9 hours of inactivity
- **Memory**: Monitor GPU memory usage and adjust batch size accordingly

### 2. Code Organization
- **Version Control**: Use GitHub for code versioning
- **Modular Code**: Keep code organized in separate files
- **Documentation**: Add comments and docstrings

### 3. Data Management
- **Dataset Size**: Keep datasets under 20GB (Kaggle free tier limit)
- **Data Versioning**: Use Kaggle datasets for version control
- **Data Backup**: Keep local backups of datasets

### 4. Training Best Practices
- **Checkpoints**: Save checkpoints every 5 epochs (already implemented)
- **Validation**: Monitor validation loss to prevent overfitting
- **Early Stopping**: Use early stopping for few-shot adaptation
- **Logging**: Log all training metrics for analysis

### 5. Model Deployment
- **Model Size**: Keep model size under 500MB for easy sharing
- **Quantization**: Use FP16 quantization for smaller model size
- **ONNX Export**: Export to ONNX for cross-platform deployment
- **Documentation**: Document model architecture and hyperparameters

### 6. Collaboration
- **Share Notebooks**: Share notebooks with team members
- **Dataset Sharing**: Make datasets public or share with team
- **Code Reviews**: Review code before training
- **Results Sharing**: Share evaluation results and insights

## Quick Start Checklist

- [ ] Create Kaggle account and enable GPU access
- [ ] Prepare and upload datasets to Kaggle
- [ ] Create new notebook with GPU accelerator
- [ ] Install dependencies
- [ ] Upload code files or clone from GitHub
- [ ] Setup dataset paths
- [ ] Run Phase 1: Layer Extraction
- [ ] Run Phase 2: Fusion Module Training
- [ ] Run Phase 4: Evaluation
- [ ] Download trained model
- [ ] (Optional) Run Phase 3: Few-Shot Adaptation
- [ ] (Optional) Export model to ONNX
- [ ] Save results and documentation

## Example Complete Training Script

```python
# Complete training script for Kaggle
import os
import sys

# Setup paths
DATA_DIR = "/kaggle/input/your-dataset-name"
MODEL_DIR = "/kaggle/working/model"
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
LOGS_DIR = "/kaggle/working/logs"

# Create directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Add code to path
sys.path.append('/kaggle/working')

# Import training functions
from src.llm.train import (
    phase1_layer_extraction,
    phase2_training,
    phase4_evaluation
)

# Phase 1: Layer Extraction
print("=" * 50)
print("Starting Phase 1: Layer Extraction")
print("=" * 50)
phase1_layer_extraction(
    output_dir=MODEL_DIR,
    device='cuda'
)

# Phase 2: Training
print("=" * 50)
print("Starting Phase 2: Fusion Module Training")
print("=" * 50)
phase2_training(
    model_dir=MODEL_DIR,
    data_dir=DATA_DIR,
    output_dir=MODEL_DIR,
    batch_size=32,
    learning_rate=3e-4,
    epochs=50,
    weight_decay=0.01,
    use_fp16=True,
    gradient_accumulation_steps=4,
    save_every=5,
    device='cuda',
    use_gradient_checkpointing=False,
    dynamic_batch_size=True,
    warmup_steps=500
)

# Phase 4: Evaluation
print("=" * 50)
print("Starting Phase 4: Evaluation")
print("=" * 50)
results = phase4_evaluation(
    model_path=f"{MODEL_DIR}/traffic_forecaster.pth",
    data_dir=DATA_DIR,
    output_dir=MODEL_DIR,
    device='cuda'
)

# Print final results
import json
print("\n" + "=" * 50)
print("Final Results")
print("=" * 50)
print(json.dumps(results, indent=2))

print("\nTraining Complete!")
print(f"Model saved to: {MODEL_DIR}/traffic_forecaster.pth")
```

## Additional Resources

### Kaggle Documentation
- Kaggle Notebooks: https://www.kaggle.com/docs/notebooks
- Kaggle Datasets: https://www.kaggle.com/docs/datasets
- Kaggle API: https://www.kaggle.com/docs/api

### Model Resources
- Hugging Face Models: https://huggingface.co/models
- TinyLlama: https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0
- DistilBERT: https://huggingface.co/distilbert-base-uncased
- Phi-3: https://huggingface.co/microsoft/Phi-3-mini-4k-instruct

### Support
- Kaggle Forums: https://www.kaggle.com/discussions
- GitHub Issues: Report issues in your repository
- Documentation: Refer to `plan_details.md` for architecture details

## Notes

1. **GPU Availability**: Free tier provides 30 hours/week of GPU time
2. **Session Limits**: Notebooks expire after 9 hours of inactivity
3. **File Size Limits**: Keep datasets under 20GB for free tier
4. **Internet Access**: Enable Internet access for downloading pre-trained models
5. **Model Saving**: All files in `/kaggle/working/` are saved when notebook is saved
6. **Checkpoints**: Save checkpoints regularly to avoid losing progress
7. **Monitoring**: Monitor GPU usage and training progress regularly
8. **Backup**: Download models regularly to avoid loss

## Conclusion

This guide provides comprehensive instructions for training the Hybrid Multi-LLM Traffic Forecasting Model on Kaggle. Follow the steps carefully, monitor training progress, and adjust hyperparameters as needed. Good luck with your training!

