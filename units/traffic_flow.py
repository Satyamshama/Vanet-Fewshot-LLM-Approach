"""
Traffic Flow Forecasting Unit
Architecture: Simple GRU-based temporal model
- 2-layer bidirectional GRU with 128 hidden units
- Output: 128-dimensional embedding
- Dataset: PEMS-BAY or METR-LA
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from pathlib import Path
import yaml


class TrafficFlowDataset(Dataset):
    """Dataset for traffic flow forecasting."""
    
    def __init__(self, data, lookback_window=6, prediction_horizon=3, 
                 split='train', train_size=0.7, val_size=0.1):
        """
        Args:
            data: numpy array, shape (num_timesteps, num_nodes, features)
            lookback_window: int, number of past timesteps to use
            prediction_horizon: int, number of future timesteps to predict
            split: str, 'train', 'val', or 'test'
            train_size: float, proportion of data for training
            val_size: float, proportion of data for validation
        """
        self.lookback_window = lookback_window
        self.prediction_horizon = prediction_horizon
        
        # Flatten spatial dimension: (timesteps, nodes, features) -> (timesteps, nodes*features)
        if data.ndim == 3:
            num_timesteps, num_nodes, num_features = data.shape
            data = data.reshape(num_timesteps, num_nodes * num_features)
        
        # Split data
        total_samples = len(data) - lookback_window - prediction_horizon + 1
        train_end = int(total_samples * train_size)
        val_end = train_end + int(total_samples * val_size)
        
        if split == 'train':
            start_idx = 0
            end_idx = train_end
        elif split == 'val':
            start_idx = train_end
            end_idx = val_end
        else:  # test
            start_idx = val_end
            end_idx = total_samples
        
        # Create sequences
        self.sequences = []
        self.targets = []
        
        for i in range(start_idx, end_idx):
            x = data[i:i+lookback_window]
            y = data[i+lookback_window:i+lookback_window+prediction_horizon]
            self.sequences.append(x)
            self.targets.append(y)
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        
        print(f"{split} set: {len(self.sequences)} samples")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor(self.targets[idx])


class TrafficFlowModel(nn.Module):
    """Simple GRU-based traffic flow forecasting model."""
    
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, output_dim=128):
        """
        Args:
            input_dim: int, dimension of input features (nodes * features)
            hidden_dim: int, hidden dimension of GRU
            num_layers: int, number of GRU layers
            output_dim: int, output embedding dimension
        """
        super(TrafficFlowModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Bidirectional GRU
        self.gru = nn.GRU(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True, 
            bidirectional=True
        )
        
        # Projection to output embedding
        self.projection = nn.Linear(hidden_dim * 2, output_dim)  # *2 for bidirectional
        
    def forward(self, x):
        """
        Args:
            x: torch.Tensor, shape (batch, lookback_window, input_dim)
        
        Returns:
            embedding: torch.Tensor, shape (batch, output_dim)
            prediction: torch.Tensor, shape (batch, prediction_horizon, input_dim)
        """
        batch_size = x.size(0)
        
        # GRU forward pass
        gru_out, hidden = self.gru(x)
        
        # Use last hidden state
        # hidden shape: (num_layers * 2, batch, hidden_dim) for bidirectional
        last_hidden = hidden[-1]  # (batch, hidden_dim) - last layer forward
        last_hidden_backward = hidden[-2]  # (batch, hidden_dim) - last layer backward
        combined_hidden = torch.cat([last_hidden, last_hidden_backward], dim=1)  # (batch, hidden_dim*2)
        
        # Get embedding
        embedding = self.projection(combined_hidden)  # (batch, output_dim)
        
        # For prediction, use last output
        last_output = gru_out[:, -1, :]  # (batch, hidden_dim*2)
        prediction = self.projection(last_output)  # (batch, output_dim)
        
        # Expand prediction to match target shape (simplified - in practice, add decoder)
        # This is a simplified version - full implementation would have a decoder
        prediction_expanded = prediction.unsqueeze(1).repeat(1, 3, 1)  # (batch, 3, output_dim)
        
        return embedding, prediction_expanded


def load_pems_data(data_path, dataset_name="PEMS-BAY", data_percent=10):
    """
    Load PEMS-BAY or METR-LA dataset.
    For Kaggle, this would load from Kaggle datasets.
    
    Args:
        data_path: str, path to data file
        dataset_name: str, "PEMS-BAY" or "METR-LA"
        data_percent: int, percentage of data to use
    
    Returns:
        numpy array: traffic data
    """
    # Placeholder - in Kaggle, load from dataset
    # For now, generate dummy data for structure
    print(f"Loading {dataset_name} dataset...")
    print(f"Using {data_percent}% of data")
    
    # Dummy data generation for structure
    # In actual implementation, load from file
    num_timesteps = int(10000 * data_percent / 100)  # ~5k samples for 10%
    num_nodes = 325 if dataset_name == "PEMS-BAY" else 207
    num_features = 1  # Speed or flow
    
    data = np.random.randn(num_timesteps, num_nodes, num_features).astype(np.float32)
    print(f"Loaded data shape: {data.shape}")
    
    return data


def train_traffic_flow_unit(config_path='configs/config.yaml', 
                           data_path='./data',
                           checkpoint_dir='./checkpoints'):
    """
    Train traffic flow forecasting unit.
    
    Args:
        config_path: str, path to config file
        data_path: str, path to data directory
        checkpoint_dir: str, directory to save checkpoints
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    unit_config = config['units']['traffic_flow']
    
    # Set device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    dataset_name = unit_config['dataset']
    data = load_pems_data(data_path, dataset_name, unit_config['data_percent'])
    
    # Create datasets
    train_dataset = TrafficFlowDataset(
        data, 
        lookback_window=unit_config['lookback_window'],
        prediction_horizon=unit_config['prediction_horizon'],
        split='train'
    )
    val_dataset = TrafficFlowDataset(
        data,
        lookback_window=unit_config['lookback_window'],
        prediction_horizon=unit_config['prediction_horizon'],
        split='val'
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=unit_config['batch_size'], 
        shuffle=True,
        num_workers=config['data']['num_workers']
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=unit_config['batch_size'], 
        shuffle=False,
        num_workers=config['data']['num_workers']
    )
    
    # Create model
    input_dim = train_dataset.sequences.shape[-1]
    model = TrafficFlowModel(
        input_dim=input_dim,
        hidden_dim=unit_config['hidden_dim'],
        num_layers=unit_config['num_layers'],
        output_dim=unit_config['output_dim']
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=unit_config['learning_rate'])
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(unit_config['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            embedding, prediction = model(batch_x)
            
            # Simplified loss - use embedding for now
            loss = criterion(prediction.mean(dim=1), batch_y.mean(dim=1))
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                embedding, prediction = model(batch_x)
                loss = criterion(prediction.mean(dim=1), batch_y.mean(dim=1))
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{unit_config['epochs']}: "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save checkpoint
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss
            }, os.path.join(checkpoint_dir, 'traffic_flow_unit.pth'))
        else:
            patience_counter += 1
            if patience_counter >= unit_config['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    print("Training completed!")
    return model


if __name__ == "__main__":
    # For Kaggle notebook execution
    model = train_traffic_flow_unit()

