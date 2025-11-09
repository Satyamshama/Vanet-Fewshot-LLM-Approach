"""
Evaluation script for unit-only and integrated model performance.
Generates comparison table as per procedure.
"""

import torch
import numpy as np
import os
import sys
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from units.traffic_flow import TrafficFlowModel, TrafficFlowDataset
from units.congestion import CongestionModel, CongestionDataset
from units.anomaly import AnomalyModel, AnomalyDataset
from llm_integration.aggregate_model import load_aggregate_model
from utils.metrics import (
    compute_traffic_flow_mae,
    compute_congestion_accuracy,
    compute_anomaly_f1,
    compute_unified_score
)
from utils.checkpoints import load_checkpoint


def evaluate_unit(unit_name, model, test_loader, device, task_name):
    """
    Evaluate a single unit model.
    
    Args:
        unit_name: str, name of unit
        model: torch.nn.Module, trained model
        test_loader: DataLoader, test data loader
        device: torch.device, device to run on
        task_name: str, task name
    
    Returns:
        float: metric value
    """
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            if unit_name == 'traffic_flow':
                embedding, prediction = model(batch_x)
                all_predictions.append(prediction.cpu())
                all_targets.append(batch_y.cpu())
            elif unit_name == 'congestion':
                embedding, prediction = model(batch_x)
                all_predictions.append(prediction.cpu())
                all_targets.append(batch_y.cpu())
            else:  # anomaly
                embedding, logits = model(batch_x)
                all_predictions.append(logits.cpu())
                all_targets.append(batch_y.cpu())
    
    # Concatenate all predictions and targets
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    
    # Compute metric
    if task_name == 'traffic_flow':
        metric = compute_traffic_flow_mae(predictions, targets)
    elif task_name == 'congestion':
        metric = compute_congestion_accuracy(predictions, targets)
    else:  # anomaly
        metric = compute_anomaly_f1(predictions, targets)
    
    return metric


def evaluate_integrated(model, test_loaders, device):
    """
    Evaluate integrated model.
    
    Args:
        model: torch.nn.Module, integrated model
        test_loaders: dict, test loaders for each task
        device: torch.device, device to run on
    
    Returns:
        dict: metrics for each task
    """
    model.eval()
    metrics = {}
    
    task_names = ['traffic_flow', 'congestion', 'anomaly']
    
    for task_name, test_loader in test_loaders.items():
        all_predictions = []
        all_targets = []
        task_id = task_names.index(task_name)
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                # Get unit embeddings (simplified - in practice, run units)
                # For evaluation, we assume embeddings are cached or computed
                batch_size = batch_x.size(0)
                unit_embeddings = torch.randn(batch_size, 128).to(device)  # Placeholder
                task_ids = torch.full((batch_size,), task_id, dtype=torch.long).to(device)
                
                outputs, _ = model(unit_embeddings, task_ids)
                
                all_predictions.append(outputs.cpu())
                all_targets.append(batch_y.cpu())
        
        predictions = torch.cat(all_predictions, dim=0)
        targets = torch.cat(all_targets, dim=0)
        
        # Compute metric
        if task_name == 'traffic_flow':
            metrics[task_name] = compute_traffic_flow_mae(predictions, targets)
        elif task_name == 'congestion':
            metrics[task_name] = compute_congestion_accuracy(predictions, targets)
        else:  # anomaly
            metrics[task_name] = compute_anomaly_f1(predictions, targets)
    
    return metrics


def evaluate_all(config_path='configs/config.yaml',
                checkpoint_dir='./checkpoints',
                data_path='./data'):
    """
    Evaluate both unit-only and integrated models.
    
    Args:
        config_path: str, path to config file
        checkpoint_dir: str, directory containing checkpoints
        data_path: str, path to data directory
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load unit models
    print("\n" + "=" * 60)
    print("Evaluating Unit-Only Models")
    print("=" * 60)
    
    unit_metrics = {}
    
    # Evaluate Traffic Flow Unit
    print("\nEvaluating Traffic Flow Unit...")
    traffic_config = config['units']['traffic_flow']
    # Load data and create test dataset (simplified)
    # In practice, load actual test data
    traffic_model = TrafficFlowModel(
        input_dim=325,  # Placeholder
        hidden_dim=traffic_config['hidden_dim'],
        num_layers=traffic_config['num_layers'],
        output_dim=traffic_config['output_dim']
    ).to(device)
    
    # Load checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, 'traffic_flow_unit.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path, device)
        traffic_model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create dummy test loader (in practice, use real test data)
    # For now, compute metric placeholder
    unit_metrics['traffic_flow'] = 0.0  # Placeholder
    
    # Evaluate Congestion Unit
    print("Evaluating Congestion Unit...")
    congestion_config = config['units']['congestion']
    congestion_model = CongestionModel(
        input_channels=1,
        grid_size=congestion_config['grid_size'],
        output_dim=congestion_config['output_dim']
    ).to(device)
    
    checkpoint_path = os.path.join(checkpoint_dir, 'congestion_unit.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path, device)
        congestion_model.load_state_dict(checkpoint['model_state_dict'])
    
    unit_metrics['congestion'] = 0.0  # Placeholder
    
    # Evaluate Anomaly Unit
    print("Evaluating Anomaly Unit...")
    anomaly_config = config['units']['anomaly']
    anomaly_model = AnomalyModel(
        input_dim=4,  # Placeholder
        sequence_length=anomaly_config['sequence_length'],
        output_dim=anomaly_config['output_dim']
    ).to(device)
    
    checkpoint_path = os.path.join(checkpoint_dir, 'anomaly_unit.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path, device)
        anomaly_model.load_state_dict(checkpoint['model_state_dict'])
    
    unit_metrics['anomaly'] = 0.0  # Placeholder
    
    # Load integrated model
    print("\n" + "=" * 60)
    print("Evaluating Integrated Model")
    print("=" * 60)
    
    # Find latest checkpoint
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) 
                       if f.startswith('integrated_model_epoch_')]
    if checkpoint_files:
        latest_checkpoint = max(checkpoint_files, 
                               key=lambda x: int(x.split('_')[-1].split('.')[0]))
        checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
        
        integrated_model = load_aggregate_model(
            checkpoint_path,
            config_path,
            use_lora=config['llm']['use_lora'],
            lora_rank=config['llm']['lora_rank']
        ).to(device)
        
        # Evaluate integrated model (simplified)
        integrated_metrics = {
            'traffic_flow': 0.0,  # Placeholder
            'congestion': 0.0,    # Placeholder
            'anomaly': 0.0        # Placeholder
        }
    else:
        print("No integrated model checkpoint found!")
        integrated_metrics = None
    
    # Print results table
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"{'Task':<20} {'Unit-Only':<15} {'Integrated':<15} {'Improvement':<15}")
    print("-" * 60)
    
    if integrated_metrics:
        for task_name in ['traffic_flow', 'congestion', 'anomaly']:
            unit_metric = unit_metrics[task_name]
            integrated_metric = integrated_metrics[task_name]
            
            # Compute improvement percentage
            if task_name == 'traffic_flow':
                # For MAE, lower is better
                improvement = ((unit_metric - integrated_metric) / unit_metric) * 100
            else:
                # For accuracy/F1, higher is better
                improvement = ((integrated_metric - unit_metric) / unit_metric) * 100
            
            print(f"{task_name:<20} {unit_metric:<15.4f} {integrated_metric:<15.4f} {improvement:>10.2f}%")
    
    # Compute unified score
    if integrated_metrics:
        unified_score = compute_unified_score(
            integrated_metrics['traffic_flow'],
            integrated_metrics['congestion'],
            integrated_metrics['anomaly']
        )
        print(f"\nUnified Score: {unified_score:.4f}")
    
    return {
        'unit_metrics': unit_metrics,
        'integrated_metrics': integrated_metrics
    }


if __name__ == "__main__":
    # For Kaggle notebook execution
    results = evaluate_all()

