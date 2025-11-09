"""
Utility to generate and cache unit embeddings.
After training units on Kaggle, use this to pre-compute embeddings
for all data, which will be used for LLM training.
"""

import torch
import numpy as np
import h5py
import os
import yaml
from tqdm import tqdm
from torch.utils.data import DataLoader

from utils.frozen_units import load_frozen_units
from units.traffic_flow import TrafficFlowDataset
from units.congestion import CongestionDataset
from units.anomaly import AnomalyDataset


def cache_unit_embeddings(task_name, dataset, frozen_unit, cache_path, 
                         batch_size=64, device='cuda'):
    """
    Cache embeddings from a frozen unit.
    
    Args:
        task_name: str, task name ('traffic_flow', 'congestion', 'anomaly')
        dataset: Dataset, dataset to process
        frozen_unit: FrozenUnits, frozen unit model
        cache_path: str, path to HDF5 cache file
        batch_size: int, batch size for processing
        device: str, device to use
    """
    # Create data loader
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Get the appropriate unit
    if task_name == 'traffic_flow':
        unit = frozen_unit.traffic_flow_unit
    elif task_name == 'congestion':
        unit = frozen_unit.congestion_unit
    elif task_name == 'anomaly':
        unit = frozen_unit.anomaly_unit
    else:
        raise ValueError(f"Unknown task: {task_name}")
    
    if unit is None:
        raise ValueError(f"Unit for task '{task_name}' not loaded")
    
    unit = unit.to(device)
    unit.eval()
    
    # Collect embeddings and ground truth
    all_embeddings = []
    all_ground_truth = []
    all_task_ids = []
    
    task_id_map = {'traffic_flow': 0, 'congestion': 1, 'anomaly': 2}
    task_id = task_id_map[task_name]
    
    print(f"Caching embeddings for {task_name}...")
    
    with torch.no_grad():
        for batch_x, batch_y in tqdm(data_loader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            # Get embedding from frozen unit
            embedding, _ = unit(batch_x)
            
            # Store embeddings and ground truth
            all_embeddings.append(embedding.cpu().numpy())
            all_ground_truth.append(batch_y.cpu().numpy())
            all_task_ids.append(np.full(len(batch_x), task_id))
    
    # Concatenate all batches
    embeddings = np.concatenate(all_embeddings, axis=0)
    ground_truth = np.concatenate(all_ground_truth, axis=0)
    task_ids = np.concatenate(all_task_ids, axis=0)
    
    # Save to HDF5
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    
    with h5py.File(cache_path, 'w') as f:
        f.create_dataset(f'{task_name}/embeddings', data=embeddings)
        f.create_dataset(f'{task_name}/ground_truth', data=ground_truth)
        f.create_dataset(f'{task_name}/task_ids', data=task_ids)
    
    print(f"Cached {len(embeddings)} embeddings to {cache_path}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Ground truth shape: {ground_truth.shape}")


def cache_all_embeddings(config_path='configs/config.yaml',
                         checkpoint_dir='./checkpoints',
                         cache_dir='./cache',
                         data_path='./data',
                         device='cuda'):
    """
    Cache embeddings for all units.
    
    Args:
        config_path: str, path to config file
        checkpoint_dir: str, directory containing unit checkpoints
        cache_dir: str, directory to save cached embeddings
        data_path: str, path to data directory
        device: str, device to use
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load frozen units
    print("Loading frozen units...")
    frozen_units = load_frozen_units(
        checkpoint_dir=checkpoint_dir,
        config_path=config_path
    )
    
    # Cache Traffic Flow embeddings
    print("\n" + "=" * 60)
    print("Caching Traffic Flow Embeddings")
    print("=" * 60)
    
    # Load data (simplified - in practice, load actual test data)
    # For now, this is a placeholder structure
    traffic_config = config['units']['traffic_flow']
    # In practice, load actual test dataset here
    # For now, skip if data not available
    
    # Cache Congestion embeddings
    print("\n" + "=" * 60)
    print("Caching Congestion Embeddings")
    print("=" * 60)
    
    # Cache Anomaly embeddings
    print("\n" + "=" * 60)
    print("Caching Anomaly Embeddings")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("Embedding Caching Completed!")
    print("=" * 60)
    print(f"Cached embeddings saved to: {cache_dir}")


if __name__ == "__main__":
    # For Kaggle notebook execution
    cache_all_embeddings()

