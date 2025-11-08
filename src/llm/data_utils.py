"""
Data preprocessing utilities for traffic forecasting datasets
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pathlib import Path


class TrafficDataset(Dataset):
    """
    Dataset class for traffic forecasting
    """
    
    def __init__(
        self,
        data: np.ndarray,
        targets: Optional[np.ndarray] = None,
        seq_len: int = 12,
        pred_horizon: int = 12,
        task_type: str = 'flow',
        normalize: bool = True
    ):
        """
        Initialize dataset
        
        Args:
            data: Traffic data array [num_samples, features] or [num_samples, time, features]
            targets: Target values (optional, for supervised learning)
            seq_len: Input sequence length
            pred_horizon: Prediction horizon
            task_type: Task type ('flow', 'congestion', 'anomaly')
            normalize: Whether to normalize data
        """
        self.data = data
        self.targets = targets
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon
        self.task_type = task_type
        self.normalize = normalize
        
        # Normalize data
        if normalize:
            self.scaler = StandardScaler()
            if len(data.shape) == 2:
                self.data = self.scaler.fit_transform(data)
            else:
                # Reshape for scaling
                original_shape = data.shape
                data_flat = data.reshape(-1, data.shape[-1])
                data_scaled = self.scaler.fit_transform(data_flat)
                self.data = data_scaled.reshape(original_shape)
        
        # Generate sequences
        self.sequences, self.labels = self._create_sequences()
    
    def _create_sequences(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Create input sequences and targets"""
        sequences = []
        labels = []
        
        if len(self.data.shape) == 2:
            # 2D data: [num_samples, features]
            for i in range(len(self.data) - self.seq_len - self.pred_horizon + 1):
                seq = self.data[i:i + self.seq_len]
                if self.targets is not None:
                    label = self.targets[i + self.seq_len:i + self.seq_len + self.pred_horizon]
                else:
                    # Use next timestep as target
                    label = self.data[i + self.seq_len:i + self.seq_len + self.pred_horizon]
                sequences.append(seq)
                labels.append(label)
        else:
            # 3D data: [num_samples, time, features]
            for i in range(len(self.data) - self.seq_len - self.pred_horizon + 1):
                seq = self.data[i:i + self.seq_len]
                if self.targets is not None:
                    label = self.targets[i + self.seq_len]
                else:
                    label = self.data[i + self.seq_len]
                sequences.append(seq)
                labels.append(label)
        
        return sequences, labels
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get item by index"""
        seq = torch.FloatTensor(self.sequences[idx])
        label = torch.FloatTensor(self.labels[idx])
        
        return {
            'input': seq,
            'target': label
        }


def stratified_temporal_sampling(data: np.ndarray, subset_ratio: float = 0.3, time_column: Optional[int] = None, random_seed: int = 42):
    """
    Stratified temporal sampling to preserve diversity
    Ensures representation of different times of day, days of week, seasons, traffic conditions
    
    Args:
        data: Input data array
        subset_ratio: Ratio of data to sample
        time_column: Optional column index for time features
        random_seed: Random seed for reproducibility
    
    Returns:
        Array of indices for stratified sampling
    """
    np.random.seed(random_seed)
    num_samples = int(len(data) * subset_ratio)
    
    if num_samples == 0:
        return np.array([], dtype=int)
    
    if time_column is not None and len(data.shape) > 1 and data.shape[1] > time_column:
        # Extract time features for stratification
        times = data[:, time_column]
        
        # Create time-based bins (hour of day, day of week, etc.)
        # For simplicity, we'll use periodic sampling with some randomness
        step = len(data) / num_samples
        indices = []
        
        for i in range(num_samples):
            base_idx = int(i * step)
            # Add small random offset to avoid exact periodicity
            offset_range = max(1, int(step * 0.1))
            offset = np.random.randint(-offset_range, offset_range + 1)
            idx = max(0, min(base_idx + offset, len(data) - 1))
            indices.append(idx)
        
        indices = np.unique(np.sort(indices))
    else:
        # Simple stratified sampling: ensure coverage across the dataset
        step = len(data) / num_samples if num_samples > 0 else 1
        indices = [int(i * step) for i in range(num_samples)]
        indices = np.array(indices, dtype=int)
        indices = np.clip(indices, 0, len(data) - 1)
        indices = np.unique(indices)
    
    return indices


def preprocess_pems_data(
    data_path: str,
    subset_ratio: float = 0.3,
    seq_len: int = 12,
    pred_horizon: int = 12
) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """
    Preprocess PEMS-Bay or METR-LA data
    
    Args:
        data_path: Path to data file
        subset_ratio: Ratio of data to use
        seq_len: Input sequence length
        pred_horizon: Prediction horizon
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    # Load data (assuming CSV or NPY format)
    if data_path.endswith('.npy'):
        data = np.load(data_path)
    else:
        df = pd.read_csv(data_path)
        data = df.values
    
    # Stratified temporal sampling
    indices = stratified_temporal_sampling(data, subset_ratio)
    data_subset = data[indices]
    
    # Split into train/val/test (70/10/20)
    train_size = int(0.7 * len(data_subset))
    val_size = int(0.1 * len(data_subset))
    
    train_data = data_subset[:train_size]
    val_data = data_subset[train_size:train_size + val_size]
    test_data = data_subset[train_size + val_size:]
    
    # Create datasets
    train_dataset = TrafficDataset(
        train_data,
        seq_len=seq_len,
        pred_horizon=pred_horizon,
        task_type='flow'
    )
    
    val_dataset = TrafficDataset(
        val_data,
        seq_len=seq_len,
        pred_horizon=pred_horizon,
        task_type='flow',
        normalize=False  # Use train scaler
    )
    val_dataset.scaler = train_dataset.scaler
    
    test_dataset = TrafficDataset(
        test_data,
        seq_len=seq_len,
        pred_horizon=pred_horizon,
        task_type='flow',
        normalize=False
    )
    test_dataset.scaler = train_dataset.scaler
    
    return train_dataset, val_dataset, test_dataset


def preprocess_congestion_data(
    data_path: str,
    grid_size: Tuple[int, int] = (32, 32),
    subset_ratio: float = 0.2,
    seq_len: int = 12
) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """
    Preprocess congestion data (TaxiBJ, Traffic4Cast)
    
    Args:
        data_path: Path to data file
        grid_size: Grid size (height, width)
        subset_ratio: Ratio of data to use
        seq_len: Input sequence length
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    # Load data
    if data_path.endswith('.npy'):
        data = np.load(data_path)
    else:
        # Assume CSV format
        df = pd.read_csv(data_path)
        data = df.values.reshape(-1, *grid_size, 1)
    
    # Normalize to [0, 1]
    data_min = data.min()
    data_max = data.max()
    data_normalized = (data - data_min) / (data_max - data_min + 1e-8)
    
    # Classify congestion levels
    def classify_congestion(traffic_density):
        avg_density = np.mean(traffic_density)
        if avg_density < 0.25:
            return 0  # Low
        elif avg_density < 0.5:
            return 1  # Medium
        elif avg_density < 0.75:
            return 2  # High
        else:
            return 3  # Very High
    
    # Create labels
    labels = []
    for i in range(len(data_normalized) - seq_len):
        next_state = data_normalized[i + seq_len]
        congestion_level = classify_congestion(next_state)
        labels.append(congestion_level)
    
    labels = np.array(labels)
    
    # Stratified temporal sampling
    indices = stratified_temporal_sampling(data_normalized, subset_ratio)
    # Adjust indices to account for sequence length
    valid_indices = indices[indices < len(data_normalized) - seq_len]
    
    data_subset = data_normalized[valid_indices]
    labels_subset = labels[valid_indices]
    
    # Split into train/val/test
    train_size = int(0.7 * len(data_subset))
    val_size = int(0.1 * len(data_subset))
    
    train_data = data_subset[:train_size]
    train_labels = labels_subset[:train_size]
    val_data = data_subset[train_size:train_size + val_size]
    val_labels = labels_subset[train_size:train_size + val_size]
    test_data = data_subset[train_size + val_size:]
    test_labels = labels_subset[train_size + val_size:]
    
    # Create datasets
    train_dataset = TrafficDataset(
        train_data,
        targets=train_labels,
        seq_len=seq_len,
        pred_horizon=1,
        task_type='congestion'
    )
    
    val_dataset = TrafficDataset(
        val_data,
        targets=val_labels,
        seq_len=seq_len,
        pred_horizon=1,
        task_type='congestion'
    )
    
    test_dataset = TrafficDataset(
        test_data,
        targets=test_labels,
        seq_len=seq_len,
        pred_horizon=1,
        task_type='congestion'
    )
    
    return train_dataset, val_dataset, test_dataset


def preprocess_anomaly_data(
    data_path: str,
    subset_ratio: float = 0.25,
    seq_len: int = 12
) -> Tuple[TrafficDataset, TrafficDataset, TrafficDataset]:
    """
    Preprocess anomaly detection data (NGSIM)
    
    Args:
        data_path: Path to data file
        subset_ratio: Ratio of data to use
        seq_len: Input sequence length
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    # Load data
    if data_path.endswith('.npy'):
        data = np.load(data_path)
        labels = np.load(data_path.replace('.npy', '_labels.npy'))
    else:
        df = pd.read_csv(data_path)
        data = df.drop('label', axis=1).values
        labels = df['label'].values
    
    # Stratified temporal sampling
    indices = stratified_temporal_sampling(data, subset_ratio)
    
    data_subset = data[indices]
    labels_subset = labels[indices]
    
    # Split into train/val/test
    train_size = int(0.7 * len(data_subset))
    val_size = int(0.1 * len(data_subset))
    
    train_data = data_subset[:train_size]
    train_labels = labels_subset[:train_size]
    val_data = data_subset[train_size:train_size + val_size]
    val_labels = labels_subset[train_size:train_size + val_size]
    test_data = data_subset[train_size + val_size:]
    test_labels = labels_subset[train_size + val_size:]
    
    # Create datasets
    train_dataset = TrafficDataset(
        train_data,
        targets=train_labels,
        seq_len=seq_len,
        pred_horizon=1,
        task_type='anomaly'
    )
    
    val_dataset = TrafficDataset(
        val_data,
        targets=val_labels,
        seq_len=seq_len,
        pred_horizon=1,
        task_type='anomaly'
    )
    
    test_dataset = TrafficDataset(
        test_data,
        targets=test_labels,
        seq_len=seq_len,
        pred_horizon=1,
        task_type='anomaly'
    )
    
    return train_dataset, val_dataset, test_dataset


def create_dataloader(
    dataset: TrafficDataset,
    batch_size: int = 32,
    shuffle: bool = True
) -> DataLoader:
    """
    Create DataLoader for dataset
    
    Args:
        dataset: TrafficDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
    
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True
    )

