# Execution Commands
## Commands to Run Code for Hybrid Multi-LLM Traffic Forecasting

## Prerequisites

### Install Dependencies

```bash
pip install -r requirements.txt
```

Key dependencies:
- torch>=2.0.0
- transformers>=4.30.0
- numpy>=1.24.0
- pandas>=2.0.0
- scikit-learn>=1.3.0

### Kaggle Setup

```bash
# Install Kaggle API
pip install kaggle

# Set up Kaggle credentials
# Place kaggle.json in ~/.kaggle/ directory
chmod 600 ~/.kaggle/kaggle.json

# Verify Kaggle setup
kaggle --version
```

## Directory Structure Setup

```bash
# Create necessary directories
mkdir -p model
mkdir -p data
mkdir -p checkpoints
mkdir -p logs
```

## Phase 1: Layer Extraction

### Run Layer Extraction

```bash
# Extract layers from pre-trained models
python src/llm/train.py --phase extract --output_dir model/
```

**Expected Output**:
- Frozen layer extractors initialized
- Fusion module initialized
- Task heads initialized
- Estimated duration: 20-30 minutes

## Phase 2: Fusion Module Training

### Training on Kaggle

```bash
# Train fusion module and task heads
python src/llm/train.py \
    --phase train \
    --model_dir model/ \
    --data_dir data/ \
    --output_dir model/ \
    --batch_size 32 \
    --learning_rate 3e-4 \
    --epochs 50 \
    --weight_decay 0.01 \
    --use_fp16 \
    --gradient_accumulation_steps 4
```

### Training with Custom Parameters

```bash
# Reduce batch size if GPU OOM
python src/llm/train.py \
    --phase train \
    --batch_size 16 \
    --learning_rate 3e-4 \
    --epochs 50 \
    --use_fp16

# With gradient checkpointing
python src/llm/train.py \
    --phase train \
    --batch_size 32 \
    --use_fp16 \
    --gradient_checkpointing

# Custom loss weights
python src/llm/train.py \
    --phase train \
    --loss_weights 0.4 0.35 0.25 \
    --epochs 50
```

### Resume Training from Checkpoint

```bash
# Resume from checkpoint
python src/llm/train.py \
    --phase train \
    --resume_from checkpoints/checkpoint_epoch_25.pth \
    --epochs 50
```

### Monitor Training

```bash
# Training with logging
python src/llm/train.py \
    --phase train \
    --log_dir logs/ \
    --save_every 5

# View training logs
tail -f logs/training.log
```

## Phase 3: Few-Shot Task Adaptation

### Few-Shot Adaptation

```bash
# Adapt to new traffic patterns
python src/llm/train.py \
    --phase few_shot \
    --model_path model/traffic_forecaster.pth \
    --few_shot_data data/few_shot/ \
    --learning_rate 1e-4 \
    --epochs 15 \
    --early_stopping_patience 5
```

## Evaluation

### Evaluate on Test Set

```bash
# Evaluate on held-out test data
python src/llm/train.py \
    --phase evaluate \
    --model_path model/traffic_forecaster.pth \
    --test_data data/test/ \
    --output_dir results/
```

### Evaluate Specific Task

```bash
# Evaluate flow prediction
python src/llm/train.py \
    --phase evaluate \
    --task flow \
    --model_path model/traffic_forecaster.pth \
    --test_data data/test/pems_bay/

# Evaluate congestion
python src/llm/train.py \
    --phase evaluate \
    --task congestion \
    --model_path model/traffic_forecaster.pth \
    --test_data data/test/taxibj/

# Evaluate anomaly detection
python src/llm/train.py \
    --phase evaluate \
    --task anomaly \
    --model_path model/traffic_forecaster.pth \
    --test_data data/test/ngsim/
```

## Data Preparation

### Preprocess Datasets

```bash
# Preprocess PEMS-Bay
python src/llm/data_utils.py \
    --dataset pems_bay \
    --input_path data/raw/pems_bay.h5 \
    --output_path data/processed/pems_bay/ \
    --subset_ratio 0.3

# Preprocess METR-LA
python src/llm/data_utils.py \
    --dataset metr_la \
    --input_path data/raw/metr_la.h5 \
    --output_path data/processed/metr_la/ \
    --subset_ratio 0.3

# Preprocess TaxiBJ
python src/llm/data_utils.py \
    --dataset taxibj \
    --input_path data/raw/taxibj/ \
    --output_path data/processed/taxibj/ \
    --subset_ratio 0.2

# Preprocess Traffic4Cast
python src/llm/data_utils.py \
    --dataset traffic4cast \
    --input_path data/raw/traffic4cast/ \
    --output_path data/processed/traffic4cast/ \
    --subset_ratio 0.3

# Preprocess NGSIM
python src/llm/data_utils.py \
    --dataset ngsim \
    --input_path data/raw/ngsim/ \
    --output_path data/processed/ngsim/ \
    --subset_ratio 0.25
```

## Model Export

### Save Model Weights

```bash
# Save final model
python src/llm/train.py \
    --phase save \
    --model_path model/traffic_forecaster.pth \
    --output_dir model/
```

### Export to ONNX

```bash
# Export to ONNX format
python src/llm/export.py \
    --model_path model/traffic_forecaster.pth \
    --output_path model/traffic_forecaster.onnx \
    --input_shape 1 12 512
```

### Quantize Model

```bash
# Quantize to FP16
python src/llm/export.py \
    --model_path model/traffic_forecaster.pth \
    --output_path model/traffic_forecaster_fp16.pth \
    --quantize fp16
```

## Kaggle Notebook Commands

### Kaggle Notebook Setup

```python
# In Kaggle Notebook
!pip install transformers accelerate

# Mount Kaggle datasets
from kaggle_datasets import KaggleDatasets
import tensorflow as tf

GCS_DS_PATH = KaggleDatasets().get_gcs_path('your-dataset-name')
```

### Training in Kaggle

```python
# Run training in Kaggle notebook
!python src/llm/train.py \
    --phase train \
    --data_dir /kaggle/input/your-dataset/ \
    --output_dir /kaggle/working/model/ \
    --batch_size 32 \
    --epochs 50 \
    --use_fp16
```

### Save Model in Kaggle

```python
# Save model to Kaggle output
import shutil
shutil.copy('model/traffic_forecaster.pth', '/kaggle/working/traffic_forecaster.pth')
```

## Inference

### Run Inference

```bash
# Single prediction
python src/llm/inference.py \
    --model_path model/traffic_forecaster.pth \
    --input_data data/test/sample.npy \
    --task flow \
    --output_path results/prediction.json

# Batch inference
python src/llm/inference.py \
    --model_path model/traffic_forecaster.pth \
    --input_data data/test/batch/ \
    --task congestion \
    --batch_size 32 \
    --output_path results/predictions.json
```

## Troubleshooting Commands

### Check GPU Memory

```bash
# Check GPU memory usage
nvidia-smi

# Monitor during training
watch -n 1 nvidia-smi
```

### Reduce Batch Size

```bash
# If GPU OOM, reduce batch size
python src/llm/train.py \
    --phase train \
    --batch_size 8 \
    --use_fp16 \
    --gradient_accumulation_steps 8
```

### Debug Mode

```bash
# Run with debug logging
python src/llm/train.py \
    --phase train \
    --debug \
    --log_level DEBUG
```

### Check Model Size

```bash
# Check model checkpoint size
ls -lh model/traffic_forecaster.pth

# Check parameter count
python src/llm/train.py \
    --phase info \
    --model_path model/traffic_forecaster.pth
```

## Complete Training Pipeline

### Full Pipeline Script

```bash
#!/bin/bash

# Phase 1: Layer Extraction
echo "Phase 1: Layer Extraction"
python src/llm/train.py --phase extract --output_dir model/

# Phase 2: Training
echo "Phase 2: Fusion Module Training"
python src/llm/train.py \
    --phase train \
    --model_dir model/ \
    --data_dir data/ \
    --output_dir model/ \
    --batch_size 32 \
    --learning_rate 3e-4 \
    --epochs 50 \
    --use_fp16 \
    --save_every 5

# Phase 3: Evaluation
echo "Phase 3: Evaluation"
python src/llm/train.py \
    --phase evaluate \
    --model_path model/traffic_forecaster.pth \
    --test_data data/test/

echo "Training complete!"
```

## Environment Variables

```bash
# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Set PyTorch threads
export OMP_NUM_THREADS=4

# Enable mixed precision
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

## Notes

- All training should be done on Kaggle
- Model weights saved to 'model/traffic_forecaster.pth'
- Use FP16 for memory efficiency
- Adjust batch size based on GPU memory
- Monitor training logs for convergence
- Save checkpoints periodically

