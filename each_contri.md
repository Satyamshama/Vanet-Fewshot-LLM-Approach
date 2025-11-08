# Contribution of Each File in Code
## File-by-File Description of Codebase Components

## Directory Structure

```
src/llm/
├── traffic_forecaster.py    # Core model architecture
├── data_utils.py            # Data preprocessing utilities
├── train.py                 # Training script
├── export.py                # Model export utilities
└── __init__.py              # Module exports
```

## Core Files

### 1. `src/llm/traffic_forecaster.py`

**Purpose**: Core model architecture implementation

**Key Components**:

#### `LayerExtractor` Class
- **Function**: Extracts and freezes specific layers from pre-trained models
- **Responsibilities**:
  - Load TinyLlama, DistilBERT, Phi-3 pre-trained models
  - Extract layers 1-4 (TinyLlama), layers 2-4 (DistilBERT), layers 27-30 (Phi-3)
  - Freeze all extracted layers (set `requires_grad=False`)
  - Handle model loading errors gracefully
- **Output**: Frozen layer modules ready for feature extraction

#### `AdaptiveFusion` Class
- **Function**: Fuses multi-scale representations from different models
- **Responsibilities**:
  - Project model outputs to common dimension (512)
  - Apply multi-head cross-attention (8 heads)
  - Layer normalization and dropout
  - Initialize weights with Xavier/He initialization
- **Parameters**: ~10M trainable parameters
- **Input**: Outputs from TinyLlama (2048 dim), DistilBERT (768 dim), Phi-3 (3072 dim)
- **Output**: Fused representation (512 dim)

#### `TaskHead` Class
- **Function**: Task-specific prediction heads
- **Responsibilities**:
  - Flow prediction head (output_dim=12)
  - Congestion head (output_dim=4)
  - Anomaly head (output_dim=1)
  - Shared architecture: 512 → 256 → 128 → output_dim
- **Parameters**: Trainable task head parameters
- **Input**: Fused features (512 dim)
- **Output**: Task-specific predictions

#### `PromptConditionedPredictor` Class
- **Function**: Few-shot learning with prompt conditioning
- **Responsibilities**:
  - Learnable prompt embeddings (10 slots)
  - Prompt attention mechanism
  - Condition fusion output on prompts
- **Usage**: Adapt to new traffic patterns with minimal data

#### `HybridTrafficForecaster` Class
- **Function**: Complete integrated model
- **Responsibilities**:
  - Integrate all components (LayerExtractor, Fusion, TaskHeads)
  - Handle forward pass through entire pipeline
  - Support multiple tasks (flow, congestion, anomaly)
  - Support few-shot learning with prompts
- **Methods**:
  - `predict_flow()`: Traffic flow prediction
  - `predict_congestion()`: Congestion classification
  - `predict_anomaly()`: Anomaly detection
  - `get_model_info()`: Model parameter statistics

#### `save_model()` Function
- **Function**: Save model checkpoint
- **Responsibilities**:
  - Save fusion module state dict
  - Save task head state dicts
  - Save prompt embeddings
  - Save configuration
  - Save to 'model/traffic_forecaster.pth'

#### `load_model()` Function
- **Function**: Load model from checkpoint
- **Responsibilities**:
  - Load model architecture
  - Load trained weights
  - Load configuration
  - Handle missing components gracefully
  - Return model and config

**Contribution**: Provides complete model architecture for hybrid multi-LLM traffic forecasting with support for multi-task learning and few-shot adaptation.

---

### 2. `src/llm/data_utils.py`

**Purpose**: Data preprocessing and dataset utilities

**Key Components**:

#### `TrafficDataset` Class
- **Function**: PyTorch Dataset class for traffic data
- **Responsibilities**:
  - Load traffic data from numpy arrays or CSV
  - Normalize data (StandardScaler or MinMaxScaler)
  - Generate temporal sequences
  - Create input-target pairs
  - Handle different task types (flow, congestion, anomaly)
- **Parameters**:
  - `seq_len`: Input sequence length (default: 12)
  - `pred_horizon`: Prediction horizon (default: 12)
  - `task_type`: Task type ('flow', 'congestion', 'anomaly')
  - `normalize`: Whether to normalize data

#### `preprocess_pems_data()` Function
- **Function**: Preprocess PEMS-Bay or METR-LA data
- **Responsibilities**:
  - Load data from file (CSV or NPY)
  - Stratified temporal sampling (subset_ratio)
  - Split into train/val/test (70/10/20)
  - Create TrafficDataset instances
  - Handle missing values
  - Z-score normalization
- **Output**: train_dataset, val_dataset, test_dataset

#### `preprocess_congestion_data()` Function
- **Function**: Preprocess congestion data (TaxiBJ, Traffic4Cast)
- **Responsibilities**:
  - Load grid-based traffic data
  - Normalize to [0, 1] range
  - Classify congestion levels (4 classes)
  - Create temporal sequences
  - Stratified sampling
- **Output**: train_dataset, val_dataset, test_dataset

#### `preprocess_anomaly_data()` Function
- **Function**: Preprocess anomaly detection data (NGSIM)
- **Responsibilities**:
  - Load trajectory data
  - Extract features (speed, acceleration, lane changes)
  - Detect anomalies
  - Create sequences
  - Stratified sampling
- **Output**: train_dataset, val_dataset, test_dataset

#### `create_dataloader()` Function
- **Function**: Create PyTorch DataLoader
- **Responsibilities**:
  - Create DataLoader from TrafficDataset
  - Set batch size and shuffle
  - Configure num_workers and pin_memory
- **Output**: DataLoader instance

**Contribution**: Provides data preprocessing pipeline for all supported datasets with stratified sampling, normalization, and sequence generation.

---

### 3. `src/llm/train.py`

**Purpose**: Training script for model training on Kaggle

**Key Components**:

#### Main Training Function
- **Function**: Orchestrate training process
- **Responsibilities**:
  - Phase 1: Layer extraction
  - Phase 2: Fusion module training
  - Phase 3: Few-shot adaptation
  - Phase 4: Evaluation
- **Arguments**:
  - `--phase`: Training phase (extract, train, few_shot, evaluate)
  - `--model_dir`: Model directory
  - `--data_dir`: Data directory
  - `--batch_size`: Batch size (default: 32)
  - `--learning_rate`: Learning rate (default: 3e-4)
  - `--epochs`: Number of epochs (default: 50)
  - `--use_fp16`: Use mixed precision training
  - `--gradient_accumulation_steps`: Gradient accumulation steps

#### Phase 1: Layer Extraction
- **Function**: Extract and freeze pre-trained model layers
- **Steps**:
  1. Load pre-trained models
  2. Extract specified layers
  3. Freeze layers
  4. Initialize fusion module and task heads
  5. Save initialization

#### Phase 2: Fusion Module Training
- **Function**: Train fusion module and task heads
- **Steps**:
  1. Load datasets
  2. Create data loaders
  3. Initialize optimizer and scheduler
  4. Training loop:
     - Forward through frozen layers (no grad)
     - Forward through fusion + heads (with grad)
     - Calculate multi-task loss
     - Backward pass with gradient clipping
     - Optimizer step
  5. Validation
  6. Save checkpoints
  7. Save final model

#### Phase 3: Few-Shot Adaptation
- **Function**: Adapt to new traffic patterns
- **Steps**:
  1. Load trained model
  2. Freeze fusion and heads
  3. Load few-shot data (5-10 examples per class)
  4. Train only prompt embeddings
  5. Early stopping
  6. Save adapted model

#### Phase 4: Evaluation
- **Function**: Evaluate model on test set
- **Steps**:
  1. Load trained model
  2. Load test data
  3. Run inference
  4. Calculate metrics (MAE, RMSE, Accuracy, F1, AUC-ROC)
  5. Save results

**Contribution**: Provides complete training pipeline for all phases with support for mixed precision, gradient accumulation, and evaluation.

---

### 4. `src/llm/export.py`

**Purpose**: Model export utilities for deployment

**Key Components**:

#### `export_to_onnx()` Function
- **Function**: Export model to ONNX format
- **Responsibilities**:
  - Load PyTorch model
  - Create dummy input
  - Export to ONNX
  - Verify ONNX model
- **Output**: ONNX model file

#### `quantize_model()` Function
- **Function**: Quantize model to FP16
- **Responsibilities**:
  - Load PyTorch model
  - Convert to FP16
  - Test inference
  - Save quantized model
- **Output**: FP16 quantized model

#### `export_model()` Function
- **Function**: Main export function
- **Responsibilities**:
  - Load model checkpoint
  - Export to ONNX (optional)
  - Quantize to FP16 (optional)
  - Save exported models
- **Arguments**:
  - `--model_path`: Path to model checkpoint
  - `--output_path`: Output path for exported model
  - `--format`: Export format (onnx, fp16)
  - `--input_shape`: Input shape for ONNX export

**Contribution**: Provides model export functionality for deployment, including ONNX export and quantization.

---

### 5. `src/llm/__init__.py`

**Purpose**: Module exports and package initialization

**Key Components**:

#### Exports
- `HybridTrafficForecaster`: Main model class
- `AdaptiveFusion`: Fusion module
- `TaskHead`: Task head class
- `LayerExtractor`: Layer extractor class
- `PromptConditionedPredictor`: Few-shot predictor
- `save_model`, `load_model`: Model persistence functions
- `TrafficDataset`: Dataset class
- `preprocess_*_data()`: Data preprocessing functions
- `create_dataloader`: DataLoader creation

**Contribution**: Provides clean module interface for importing components.

---

## Supporting Files

### 6. `requirements.txt`

**Purpose**: Python dependencies

**Key Dependencies**:
- `torch>=2.0.0`: PyTorch deep learning framework
- `transformers>=4.30.0`: Hugging Face transformers for pre-trained models
- `numpy>=1.24.0`: Numerical computing
- `pandas>=2.0.0`: Data manipulation
- `scikit-learn>=1.3.0`: Machine learning utilities
- `tqdm>=4.65.0`: Progress bars

**Contribution**: Specifies all required dependencies for the project.

---

### 7. `setup.py`

**Purpose**: Package setup and installation

**Key Components**:
- Package metadata
- Dependency installation
- Entry points
- Package structure

**Contribution**: Enables package installation and distribution.

---

## File Relationships

```
traffic_forecaster.py (Model Architecture)
    ↓
train.py (Training Script)
    ↓
data_utils.py (Data Preprocessing)
    ↓
export.py (Model Export)
```

## Data Flow

1. **Data Preprocessing** (`data_utils.py`):
   - Raw data → Preprocessed datasets → DataLoaders

2. **Model Architecture** (`traffic_forecaster.py`):
   - Input data → LayerExtractor → AdaptiveFusion → TaskHeads → Predictions

3. **Training** (`train.py`):
   - DataLoaders → Model → Loss → Optimization → Checkpoints

4. **Export** (`export.py`):
   - Checkpoints → ONNX/FP16 → Deployed Model

## Key Design Decisions

1. **Modular Architecture**: Each component is independent and reusable
2. **Flexible Data Loading**: Support for multiple dataset formats
3. **Training Phases**: Separate phases for extraction, training, and adaptation
4. **Memory Efficiency**: FP16, gradient accumulation, dynamic batching
5. **Deployment Ready**: ONNX export and quantization support

## Contribution Summary

- **traffic_forecaster.py**: Core model architecture (~700 lines)
- **data_utils.py**: Data preprocessing (~300 lines)
- **train.py**: Training pipeline (~500 lines)
- **export.py**: Model export (~200 lines)
- **__init__.py**: Module exports (~50 lines)

**Total**: ~1750 lines of code for complete traffic forecasting system.

