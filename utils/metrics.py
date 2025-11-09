"""
Simplified metrics for evaluation.
According to procedure: MAE for traffic flow, Accuracy for congestion, F1 for anomaly.
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_traffic_flow_mae(predictions, targets):
    """
    Compute Mean Absolute Error for traffic flow forecasting.
    
    Args:
        predictions: torch.Tensor, shape (batch, num_nodes, timesteps)
        targets: torch.Tensor, shape (batch, num_nodes, timesteps)
    
    Returns:
        float: MAE value
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    mae = np.mean(np.abs(predictions - targets))
    return float(mae)


def compute_congestion_accuracy(predictions, targets):
    """
    Compute Accuracy for congestion forecasting (binary classification per cell).
    
    Args:
        predictions: torch.Tensor, shape (batch, 32, 32, 2) or (batch, 32*32*2)
        targets: torch.Tensor, shape (batch, 32, 32) or (batch, 32*32)
    
    Returns:
        float: Accuracy value
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    # Reshape if needed
    if predictions.ndim == 2:
        # Reshape from (batch, 32*32*2) to (batch, 32, 32, 2)
        batch_size = predictions.shape[0]
        predictions = predictions.reshape(batch_size, 32, 32, 2)
    
    if targets.ndim == 2 and targets.shape[1] != 32:
        # Reshape from (batch, 32*32) to (batch, 32, 32)
        batch_size = targets.shape[0]
        targets = targets.reshape(batch_size, 32, 32)
    
    # Get predicted classes
    pred_classes = np.argmax(predictions, axis=-1)  # (batch, 32, 32)
    
    # Flatten for accuracy computation
    pred_flat = pred_classes.flatten()
    target_flat = targets.flatten()
    
    accuracy = accuracy_score(target_flat, pred_flat)
    return float(accuracy)


def compute_anomaly_f1(predictions, targets):
    """
    Compute F1-score for anomaly detection (binary classification).
    
    Args:
        predictions: torch.Tensor, shape (batch, 2) - logits
        targets: torch.Tensor, shape (batch,) - class labels
    
    Returns:
        float: F1-score value
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    # Get predicted classes
    pred_classes = np.argmax(predictions, axis=-1)
    
    # Compute F1-score
    f1 = f1_score(targets, pred_classes, average='binary')
    return float(f1)


def compute_unified_score(traffic_mae, congestion_acc, anomaly_f1, 
                         traffic_mae_max=100.0):
    """
    Compute unified overall score.
    
    Overall_Score = (1 - normalized_MAE + Accuracy + F1) / 3
    
    Args:
        traffic_mae: float, MAE for traffic flow
        congestion_acc: float, Accuracy for congestion
        anomaly_f1: float, F1-score for anomaly
        traffic_mae_max: float, maximum MAE for normalization
    
    Returns:
        float: Unified score between 0 and 1
    """
    normalized_mae = min(traffic_mae / traffic_mae_max, 1.0)
    score = (1 - normalized_mae + congestion_acc + anomaly_f1) / 3.0
    return float(score)


def get_task_metric(task_name):
    """
    Get the appropriate metric function for a task.
    
    Args:
        task_name: str, one of ['traffic_flow', 'congestion', 'anomaly']
    
    Returns:
        callable: Metric function
    """
    metrics = {
        'traffic_flow': compute_traffic_flow_mae,
        'congestion': compute_congestion_accuracy,
        'anomaly': compute_anomaly_f1
    }
    return metrics.get(task_name)

