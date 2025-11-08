# Hybrid Multi-LLM Architecture for Multi-Task Traffic Forecasting
## Detailed Architecture and Model Working Plan

## Project Goal

Resource-efficient traffic forecasting system leveraging selective layers from TinyLlama, DistilBERT, and Phi-3-Mini. Supports multi-task prediction: traffic flow, congestion, anomaly detection, across multiple datasets. All training to be done on Kaggle, with model weights saved in the 'model' directory.

## Core Architectural Components

### 1. Layer Extraction Strategy

**Early Layers: TinyLlama layers 1-4**
- Purpose: Extract low-level spatiotemporal features
- Input dimension: Variable (projected to 2048)
- Output dimension: 2048
- Function: Capture speed variations, density fluctuations, basic traffic flow patterns
- Implementation: Extract `tinyllama.model.layers[0:4]` from pre-trained model

**Middle Layers: DistilBERT layers 2-4**
- Purpose: Contextual spatial-temporal patterns
- Input dimension: Variable (projected to 768)
- Output dimension: 768
- Function: Build contextual understanding of spatial correlations between sensors and temporal dependencies
- Implementation: Extract `distilbert.transformer.layer[1:4]` from pre-trained model

**Late Layers: Phi-3-Mini layers 27-30**
- Purpose: High-level reasoning and anomaly detection
- Input dimension: Variable (projected to 3072)
- Output dimension: 3072
- Function: Complex pattern recognition, anomaly identification, predictive capabilities
- Implementation: Extract `phi3.model.layers[26:30]` from pre-trained model

**Freezing Strategy**: All extracted layers are frozen—no gradient updates. Set `requires_grad=False` for all parameters.

### 2. Adaptive Fusion Module

**Architecture**:
- Common dimension (hidden_dim): 512
- Input projections:
  - TinyLlama: 2048 → 512
  - DistilBERT: 768 → 512
  - Phi-3: 3072 → 512
- Fusion mechanism: Multi-head cross-attention
  - Number of heads: 8
  - Attention mechanism: Cross-attention over concatenated projected outputs
- Regularization:
  - Layer normalization after attention
  - Dropout: 0.1

**Learnable Parameters**: Only fusion module parameters are trainable (~10M parameters).

### 3. Task-Specific Prediction Heads

**Shared Architectural Pattern**:
- Input dimension: 512 (from fusion module)
- Hidden layers: 512 → 256 → 128
- Dropout: 0.15 (first layer), 0.1 (second layer)
- Activation: ReLU between layers

**Task Heads**:
1. **Flow Prediction Head** (output_dim=12)
   - Tasks: PEMS-Bay, METR-LA
   - Output: 12 timesteps of traffic flow prediction
   - Loss: MAE (Mean Absolute Error)

2. **Congestion Head** (output_dim=4)
   - Tasks: TaxiBJ, Traffic4Cast
   - Output: 4 congestion levels (low, medium, high, very high)
   - Loss: Cross-Entropy

3. **Anomaly Head** (output_dim=1)
   - Tasks: NGSIM
   - Output: Binary anomaly detection (0: normal, 1: anomaly)
   - Loss: BCE (Binary Cross-Entropy)

## Dataset Integration

### Datasets and Subset Sizes

| Dataset | Task | Subset Size | Purpose |
|---------|------|-------------|---------|
| NGSIM | Anomaly Detection | 25% | Detect unusual traffic events |
| TaxiBJ | Congestion Forecasting | 20% | Predict traffic congestion levels |
| Traffic4Cast | Congestion Forecasting | 30% | Cross-city congestion patterns |
| PEMS-Bay | Traffic Flow Prediction | 30% | Sensor-based flow prediction |
| METR-LA | Traffic Flow Prediction | 30% | Metropolitan flow patterns |

### Data Preprocessing

**Stratified Temporal Sampling**:
- Preserve temporal diversity (different times of day, days of week, seasons)
- Preserve traffic condition diversity (free flow, congestion, incidents)
- Ensure balanced representation across time periods

**Normalization**:
- Traffic speeds: Normalize to [0, 1] range
- Sensor readings: Z-score normalization (mean=0, std=1)
- Missing values: Forward-fill or interpolation

**Sequence Generation**:
- Input sequence length: 12 timesteps (configurable)
- Prediction horizon: 12 timesteps for flow prediction
- Sliding window approach for temporal sequences

## Training Protocol

### Phase 1: Layer Extraction (20-30 minutes)

**Operations**:
1. Load pre-trained TinyLlama, DistilBERT, and Phi-3 models
2. Extract specified layer ranges:
   - TinyLlama: layers 0-3 (indices 0:4)
   - DistilBERT: layers 1-3 (indices 1:4)
   - Phi-3: layers 26-29 (indices 26:30)
3. Freeze all extracted parameters (`requires_grad=False`)
4. Initialize fusion module and task heads with Xavier/He initialization

**Output**: Frozen layer extractors, initialized fusion module, initialized task heads

### Phase 2: Fusion Module Training (40-50 epochs)

**Objective**: Train only the adaptive fusion and selected task heads.

**Hyperparameters**:
- Optimizer: AdamW
- Learning rate: 3×10⁻⁴
- Weight decay: 0.01
- Batch size: 32 (reduce to 16 or 8 if GPU OOM)
- Epochs: 40-50
- Scheduler: CosineAnnealingLR
- Warmup steps: 500
- Gradient clipping: 1.0
- Mixed precision: FP16
- Gradient accumulation: 4 steps (effective batch size = 32 × 4 = 128)

**Multi-Task Loss Function**:
```
L_total = 0.4 × L_flow + 0.35 × L_congestion + 0.25 × L_anomaly
```

Where:
- L_flow = MAE(y_flow, ŷ_flow) for PEMS-Bay, METR-LA
- L_congestion = CrossEntropy(y_cong, ŷ_cong) for TaxiBJ, Traffic4Cast
- L_anomaly = BCE(y_anom, ŷ_anom) for NGSIM

**Training Procedure**:
1. Forward pass through frozen layers (no gradients)
2. Forward pass through fusion module (with gradients)
3. Forward pass through task heads (with gradients)
4. Calculate multi-task loss
5. Backward pass with gradient clipping
6. Optimizer step
7. Save checkpoints every 5 epochs
8. Save final weights to 'model/traffic_forecaster.pth'

**Memory Optimization**:
- Mixed precision training (FP16)
- Gradient checkpointing for large sequences
- Dynamic batch sizing based on GPU memory
- Gradient accumulation for effective large batch training

### Phase 3: Few-Shot Task Adaptation (10-15 epochs)

**Objective**: Adapt to unseen traffic patterns using minimal labeled examples (5-10 samples per class).

**Protocol**:
1. Freeze fusion module and base task heads
2. Update only prompt embeddings using 5-10 examples per new class
3. Learning rate: 1×10⁻⁴
4. Train for 10-15 epochs with early stopping (patience=5)
5. Use lower learning rate for stability

**Usage**: Generalize to new traffic classes with minimal data.

## Evaluation

### Task-Specific Metrics

**Flow Prediction (PEMS-Bay, METR-LA)**:
- MAE (Mean Absolute Error): Target < 5 km/h
- RMSE (Root Mean Squared Error): Target < 6.5 km/h

**Congestion Classification (TaxiBJ, Traffic4Cast)**:
- Accuracy: Target > 75%
- F1-Score: Weighted average for imbalanced classes

**Anomaly Detection (NGSIM)**:
- AUC-ROC: Target > 0.80
- PR-AUC: Precision-Recall AUC for rare anomalies

### Evaluation Protocol

1. **In-Distribution Testing**: Test on held-out data (70% of dataset)
2. **Few-Shot Transfer**: Evaluate with 5-shot adaptation on new scenarios
3. **Zero-Shot Transfer**: Evaluate on completely unseen datasets
4. **Temporal Robustness**: Test on future/unseen temporal ranges

### Target Benchmarks

| Task | Metric | Target |
|------|--------|--------|
| Flow | MAE | < 5 km/h |
| Congestion | Accuracy | > 75% |
| Anomaly | AUC-ROC | > 0.80 |

## Deployment Plan

### Model Export

After training on Kaggle:

1. **Save Model Weights**:
   - Save all weights to 'model/traffic_forecaster.pth'
   - Include: fusion module, each task head, prompt embeddings, config
   - Format: PyTorch checkpoint dictionary

2. **Optional Optimizations**:
   - Quantization: FP32 → FP16 (2x speedup, 50% memory reduction)
   - ONNX Export: Cross-platform deployment, framework independence

3. **Model Serving**:
   - Load model from checkpoint
   - Set to evaluation mode
   - Support batch inference
   - Provide API endpoints for predictions

## Resource Constraints & Optimization

### Parameter Counts
- Total trainable parameters: ~10M (fusion + heads only)
- Total frozen parameters: ~1.2B (extracted layers from pre-trained models)

### GPU Memory
- Training: 6 GB
- Inference: 3 GB

### Optimization Techniques
1. **Mixed Precision Training (FP16)**: 2x speedup, 50% memory reduction
2. **Gradient Checkpointing**: Trade computation for memory
3. **Dynamic Batch Sizing**: Automatically adjust based on GPU memory
4. **Gradient Accumulation**: Effective large batch training

## Best Practices

### Memory Management
- Monitor memory usage: reduce batch size, enable gradient checkpointing, FP16 if OOM
- Dynamic batch sizing based on available GPU memory
- Use gradient accumulation for effective large batches

### Training Stability
- Training divergence: lower LR, check normalization, increase grad clipping
- Overfitting: increase dropout, add weight decay
- Hyperparameter adjustment: responsive LR scheduling and early stopping

### Data Quality
- Ensure proper normalization
- Handle missing values appropriately
- Verify data quality and preprocessing
- Check for extreme values in data

## Model Architecture Summary

```
Input Data (traffic features)
    ↓
Input Projections (to model-specific dimensions)
    ↓
┌─────────────────────────────────────────┐
│ Layer Extraction (Frozen)               │
│  ├─ TinyLlama Layers 1-4 (2048 dim)    │
│  ├─ DistilBERT Layers 2-4 (768 dim)    │
│  └─ Phi-3 Layers 27-30 (3072 dim)      │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ Adaptive Fusion Module (Trainable)      │
│  ├─ Projections (2048/768/3072 → 512)  │
│  ├─ Cross-Attention (8 heads)          │
│  └─ Layer Norm + Dropout               │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ Task-Specific Heads (Trainable)         │
│  ├─ Flow Head (512 → 256 → 128 → 12)   │
│  ├─ Congestion Head (512 → 256 → 128 → 4) │
│  └─ Anomaly Head (512 → 256 → 128 → 1) │
└─────────────────────────────────────────┘
    ↓
Predictions (flow/congestion/anomaly)
```

## Training Flow

1. **Data Loading**: Load and preprocess datasets with stratified sampling
2. **Layer Extraction**: Extract and freeze pre-trained model layers
3. **Model Initialization**: Initialize fusion module and task heads
4. **Training Loop**: 
   - Forward through frozen layers (no grad)
   - Forward through fusion + heads (with grad)
   - Calculate multi-task loss
   - Backward pass with gradient clipping
   - Optimizer step
5. **Validation**: Evaluate on validation set
6. **Checkpointing**: Save model weights periodically
7. **Final Export**: Save final model to 'model' directory

## Implementation Notes

- All training to be done on Kaggle
- Model weights saved to 'model/traffic_forecaster.pth'
- Support for mixed precision training (FP16)
- Gradient accumulation for effective large batch training
- Dynamic batch sizing for memory management
- Early stopping for few-shot adaptation
- Comprehensive evaluation metrics for all tasks

