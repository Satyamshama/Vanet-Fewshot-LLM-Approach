"""
Checkpoint save/load utilities.
Simplified checkpoint format as per procedure.
"""

import torch
import os
from pathlib import Path


def save_checkpoint(checkpoint_dict, filepath, is_best=False):
    """
    Save checkpoint to file.
    
    Checkpoint format:
    {
        'units': {
            'traffic': unit_state_dict,
            'congestion': unit_state_dict,
            'anomaly': unit_state_dict
        },
        'llm': llm_state_dict,
        'task_heads': heads_state_dict,
        'epoch': epoch,
        'metrics': {'val_loss': X, 'val_acc': Y}
    }
    
    Args:
        checkpoint_dict: dict, checkpoint data
        filepath: str, path to save checkpoint
        is_best: bool, if True, also save as 'best_model.pth'
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    # Save checkpoint
    torch.save(checkpoint_dict, filepath)
    
    # Save best model if specified
    if is_best:
        best_path = os.path.join(os.path.dirname(filepath), 'best_model.pth')
        torch.save(checkpoint_dict, best_path)


def load_checkpoint(filepath, device='cuda'):
    """
    Load checkpoint from file.
    
    Args:
        filepath: str, path to checkpoint file
        device: str, device to load checkpoint on
    
    Returns:
        dict: Checkpoint data
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device)
    return checkpoint


def save_unit_checkpoint(unit_name, model_state_dict, epoch, metrics, 
                         checkpoint_dir='./checkpoints'):
    """
    Save individual unit checkpoint.
    
    Args:
        unit_name: str, name of unit ('traffic', 'congestion', 'anomaly')
        model_state_dict: dict, model state dictionary
        epoch: int, current epoch
        metrics: dict, validation metrics
        checkpoint_dir: str, directory to save checkpoint
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model_state_dict,
        'epoch': epoch,
        'metrics': metrics
    }
    
    filepath = os.path.join(checkpoint_dir, f'{unit_name}_unit.pth')
    torch.save(checkpoint, filepath)
    print(f"Saved {unit_name} unit checkpoint to {filepath}")


def load_unit_checkpoint(unit_name, checkpoint_dir='./checkpoints', device='cuda'):
    """
    Load individual unit checkpoint.
    
    Args:
        unit_name: str, name of unit
        checkpoint_dir: str, directory containing checkpoint
        device: str, device to load on
    
    Returns:
        dict: Checkpoint data
    """
    filepath = os.path.join(checkpoint_dir, f'{unit_name}_unit.pth')
    return load_checkpoint(filepath, device)


def save_integrated_checkpoint(units_dict, llm_state_dict, task_heads_dict,
                               epoch, metrics, checkpoint_dir='./checkpoints'):
    """
    Save integrated model checkpoint.
    
    Args:
        units_dict: dict, state dicts for all units
        llm_state_dict: dict, LLM state dict
        task_heads_dict: dict, task heads state dicts
        epoch: int, current epoch
        metrics: dict, validation metrics
        checkpoint_dir: str, directory to save checkpoint
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'units': units_dict,
        'llm': llm_state_dict,
        'task_heads': task_heads_dict,
        'epoch': epoch,
        'metrics': metrics
    }
    
    filepath = os.path.join(checkpoint_dir, f'integrated_model_epoch_{epoch}.pth')
    torch.save(checkpoint, filepath)
    print(f"Saved integrated model checkpoint to {filepath}")


def load_integrated_checkpoint(checkpoint_path, device='cuda'):
    """
    Load integrated model checkpoint.
    
    Args:
        checkpoint_path: str, path to checkpoint file
        device: str, device to load on
    
    Returns:
        dict: Checkpoint data
    """
    return load_checkpoint(checkpoint_path, device)

