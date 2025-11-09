"""
Simple inference script demonstrating task routing.
Shows how to use the integrated model for inference on different tasks.
"""

import torch
import numpy as np
import os
import sys
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_integration.aggregate_model import load_aggregate_model
from utils.frozen_units import load_frozen_units
from utils.checkpoints import load_checkpoint


def infer_traffic_flow(model, frozen_units, input_data, device='cuda'):
    """
    Infer traffic flow forecasting.
    
    Args:
        model: AggregateModel, integrated LLM model
        frozen_units: FrozenUnits, frozen unit models
        input_data: torch.Tensor, shape (batch, lookback_window, input_dim)
        device: str, device to use
    
    Returns:
        torch.Tensor: predicted traffic flow
    """
    # Get embedding from frozen traffic flow unit
    with torch.no_grad():
        unit_embedding, _ = frozen_units.traffic_flow_unit(input_data.to(device))
    
    # Task ID for traffic flow: 0
    task_id = torch.tensor([0], device=device)
    
    # Forward through LLM
    with torch.no_grad():
        output, _ = model(unit_embedding, task_id)
    
    return output


def infer_congestion(model, frozen_units, input_data, device='cuda'):
    """
    Infer congestion forecasting.
    
    Args:
        model: AggregateModel, integrated LLM model
        frozen_units: FrozenUnits, frozen unit models
        input_data: torch.Tensor, shape (batch, C, T, H, W)
        device: str, device to use
    
    Returns:
        torch.Tensor: predicted congestion map
    """
    # Get embedding from frozen congestion unit
    with torch.no_grad():
        unit_embedding, _ = frozen_units.congestion_unit(input_data.to(device))
    
    # Task ID for congestion: 1
    task_id = torch.tensor([1], device=device)
    
    # Forward through LLM
    with torch.no_grad():
        output, _ = model(unit_embedding, task_id)
    
    # Reshape to grid format
    output = output.view(-1, 32, 32, 2)
    
    return output


def infer_anomaly(model, frozen_units, input_data, device='cuda'):
    """
    Infer anomaly detection.
    
    Args:
        model: AggregateModel, integrated LLM model
        frozen_units: FrozenUnits, frozen unit models
        input_data: torch.Tensor, shape (batch, sequence_length, input_dim)
        device: str, device to use
    
    Returns:
        torch.Tensor: predicted anomaly probabilities
    """
    # Get embedding from frozen anomaly unit
    with torch.no_grad():
        unit_embedding, _ = frozen_units.anomaly_unit(input_data.to(device))
    
    # Task ID for anomaly: 2
    task_id = torch.tensor([2], device=device)
    
    # Forward through LLM
    with torch.no_grad():
        output, _ = model(unit_embedding, task_id)
    
    # Apply softmax to get probabilities
    probs = torch.softmax(output, dim=-1)
    
    return probs


def infer_task(model, frozen_units, input_data, task_name, device='cuda'):
    """
    Infer on a specific task.
    
    Args:
        model: AggregateModel, integrated LLM model
        frozen_units: FrozenUnits, frozen unit models
        input_data: torch.Tensor, input data (format depends on task)
        task_name: str, one of ['traffic_flow', 'congestion', 'anomaly']
        device: str, device to use
    
    Returns:
        torch.Tensor: task-specific output
    """
    if task_name == 'traffic_flow':
        return infer_traffic_flow(model, frozen_units, input_data, device)
    elif task_name == 'congestion':
        return infer_congestion(model, frozen_units, input_data, device)
    elif task_name == 'anomaly':
        return infer_anomaly(model, frozen_units, input_data, device)
    else:
        raise ValueError(f"Unknown task: {task_name}")


def load_inference_model(checkpoint_path, config_path='configs/config.yaml', 
                        unit_checkpoint_dir='./checkpoints', device='cuda'):
    """
    Load integrated model and frozen units for inference.
    
    Args:
        checkpoint_path: str, path to integrated model checkpoint
        config_path: str, path to config file
        unit_checkpoint_dir: str, directory containing unit checkpoints
        device: str, device to use
    
    Returns:
        tuple: (model, frozen_units)
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    llm_config = config['llm']
    
    # Load integrated model
    print("Loading integrated model...")
    model = load_aggregate_model(
        checkpoint_path,
        config_path,
        use_lora=llm_config['use_lora'],
        lora_rank=llm_config['lora_rank']
    ).to(device)
    model.eval()
    
    # Load frozen units
    print("Loading frozen units...")
    frozen_units = load_frozen_units(
        checkpoint_dir=unit_checkpoint_dir,
        config_path=config_path
    )
    
    return model, frozen_units


def demo_inference(config_path='configs/config.yaml',
                   checkpoint_dir='./checkpoints',
                   unit_checkpoint_dir='./checkpoints',
                   device='cuda'):
    """
    Demonstrate inference on all tasks.
    
    Args:
        config_path: str, path to config file
        checkpoint_dir: str, directory containing integrated model checkpoints
        unit_checkpoint_dir: str, directory containing unit checkpoints
        device: str, device to use
    """
    # Find latest checkpoint
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) 
                        if f.startswith('integrated_model_epoch_')]
    
    if not checkpoint_files:
        print("No integrated model checkpoint found!")
        print("Please train the integrated model first using train_integrated.py")
        return
    
    latest_checkpoint = max(checkpoint_files, 
                           key=lambda x: int(x.split('_')[-1].split('.')[0]))
    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
    
    print("=" * 60)
    print("Inference Demo")
    print("=" * 60)
    print(f"Loading checkpoint: {checkpoint_path}")
    
    # Load model and frozen units
    model, frozen_units = load_inference_model(
        checkpoint_path,
        config_path,
        unit_checkpoint_dir,
        device
    )
    
    print("\n" + "=" * 60)
    print("Task 1: Traffic Flow Forecasting")
    print("=" * 60)
    
    # Dummy traffic flow input
    batch_size = 1
    lookback_window = 6
    input_dim = 325  # PEMS-BAY default
    traffic_input = torch.randn(batch_size, lookback_window, input_dim).to(device)
    
    traffic_output = infer_traffic_flow(model, frozen_units, traffic_input, device)
    print(f"Input shape: {traffic_input.shape}")
    print(f"Output shape: {traffic_output.shape}")
    print(f"Output sample: {traffic_output[0, :5]}")
    
    print("\n" + "=" * 60)
    print("Task 2: Congestion Forecasting")
    print("=" * 60)
    
    # Dummy congestion input
    C, T, H, W = 1, 4, 32, 32
    congestion_input = torch.randn(batch_size, C, T, H, W).to(device)
    
    congestion_output = infer_congestion(model, frozen_units, congestion_input, device)
    print(f"Input shape: {congestion_input.shape}")
    print(f"Output shape: {congestion_output.shape}")
    print(f"Output sample (first cell): {congestion_output[0, 0, 0, :]}")
    
    print("\n" + "=" * 60)
    print("Task 3: Anomaly Detection")
    print("=" * 60)
    
    # Dummy anomaly input
    sequence_length = 30
    input_dim = 4
    anomaly_input = torch.randn(batch_size, sequence_length, input_dim).to(device)
    
    anomaly_output = infer_anomaly(model, frozen_units, anomaly_input, device)
    print(f"Input shape: {anomaly_input.shape}")
    print(f"Output shape: {anomaly_output.shape}")
    print(f"Anomaly probabilities: {anomaly_output[0]}")
    print(f"Predicted class: {torch.argmax(anomaly_output[0]).item()}")
    
    print("\n" + "=" * 60)
    print("Inference Demo Completed!")
    print("=" * 60)


if __name__ == "__main__":
    # For Kaggle notebook execution
    demo_inference()

