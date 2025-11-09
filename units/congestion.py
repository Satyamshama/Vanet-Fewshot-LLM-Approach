"""
Congestion Forecasting Unit
Architecture: Simple 2D CNN + LSTM
- 3-layer CNN for spatial features
- Single LSTM layer for temporal modeling
- Output: 128-dimensional embedding
- Dataset: TaxiBJ or Traffic4Cast
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import yaml


class CongestionDataset(Dataset):
    """Dataset for congestion forecasting."""
    
    def __init__(self, data, grid_size=32, temporal_depth=4, 
                 split='train', train_size=0.7, val_size=0.1):
        """
        Args:
            data: numpy array, shape (num_timesteps, height, width, channels)
            grid_size: int, target grid size (32x32)
            temporal_depth: int, number of frames to use
            split: str, 'train', 'val', or 'test'
            train_size: float, proportion of data for training
            val_size: float, proportion of data for validation
        """
        self.grid_size = grid_size
        self.temporal_depth = temporal_depth
        
        # Resize to grid_size if needed
        if data.shape[1] != grid_size or data.shape[2] != grid_size:
            # Simple downsampling using torch (no scipy dependency)
            import torch.nn.functional as F
            data_tensor = torch.FloatTensor(data).permute(0, 3, 1, 2)  # (T, C, H, W)
            data_tensor = F.interpolate(data_tensor, size=(grid_size, grid_size), 
                                       mode='bilinear', align_corners=False)
            data = data_tensor.permute(0, 2, 3, 1).numpy()  # (T, H, W, C)
        
        # Split data
        total_samples = len(data) - temporal_depth + 1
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
            x = data[i:i+temporal_depth]  # (temporal_depth, H, W, C)
            y = data[i+temporal_depth-1]  # Next frame (H, W, C)
            self.sequences.append(x)
            self.targets.append(y)
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        
        print(f"{split} set: {len(self.sequences)} samples")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        # Convert to (C, T, H, W) format for CNN
        seq = self.sequences[idx]  # (T, H, W, C)
        seq = np.transpose(seq, (3, 0, 1, 2))  # (C, T, H, W)
        
        target = self.targets[idx]  # (H, W, C)
        # Convert to binary classification (congested/not congested)
        target_binary = (target.mean(axis=-1) > 0.5).astype(np.int64)  # (H, W)
        
        return torch.FloatTensor(seq), torch.LongTensor(target_binary)


class CongestionModel(nn.Module):
    """Simple CNN-LSTM model for congestion forecasting."""
    
    def __init__(self, input_channels=1, grid_size=32, output_dim=128):
        """
        Args:
            input_channels: int, number of input channels
            grid_size: int, grid size (32x32)
            output_dim: int, output embedding dimension
        """
        super(CongestionModel, self).__init__()
        
        # 3-layer CNN for spatial features
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)  # Global average pooling
        )
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        
        # Projection to output embedding
        self.projection = nn.Linear(128, output_dim)
        
    def forward(self, x):
        """
        Args:
            x: torch.Tensor, shape (batch, C, T, H, W)
        
        Returns:
            embedding: torch.Tensor, shape (batch, output_dim)
            prediction: torch.Tensor, shape (batch, H, W, 2) - logits
        """
        batch_size, C, T, H, W = x.size()
        
        # Process each timestep through CNN
        cnn_features = []
        for t in range(T):
            x_t = x[:, :, t, :, :]  # (batch, C, H, W)
            feat = self.cnn(x_t)  # (batch, 128, 1, 1)
            feat = feat.squeeze(-1).squeeze(-1)  # (batch, 128)
            cnn_features.append(feat)
        
        # Stack for LSTM: (batch, T, 128)
        cnn_features = torch.stack(cnn_features, dim=1)
        
        # LSTM forward pass
        lstm_out, (hidden, _) = self.lstm(cnn_features)
        
        # Use last hidden state
        last_hidden = hidden[-1]  # (batch, 128)
        
        # Get embedding
        embedding = self.projection(last_hidden)  # (batch, output_dim)
        
        # For prediction, use last LSTM output
        last_output = lstm_out[:, -1, :]  # (batch, 128)
        prediction_logits = self.projection(last_output)  # (batch, output_dim)
        
        # Expand to grid size (simplified - in practice, add decoder)
        # This is a simplified version
        prediction_expanded = prediction_logits.unsqueeze(1).unsqueeze(1).repeat(1, 32, 32, 1)
        prediction_expanded = prediction_expanded[:, :, :, :2]  # (batch, 32, 32, 2)
        
        return embedding, prediction_expanded


def load_taxibj_data(data_path, data_percent=10):
    """
    Load TaxiBJ dataset.
    For Kaggle, this would load from Kaggle datasets.
    
    Args:
        data_path: str, path to data file
        data_percent: int, percentage of data to use
    
    Returns:
        numpy array: congestion data
    """
    print(f"Loading TaxiBJ dataset...")
    print(f"Using {data_percent}% of data")
    
    # Dummy data generation for structure
    num_timesteps = int(25000 * data_percent / 100)  # ~2.5k samples for 10%
    grid_size = 32
    num_channels = 1
    
    data = np.random.rand(num_timesteps, grid_size, grid_size, num_channels).astype(np.float32)
    print(f"Loaded data shape: {data.shape}")
    
    return data


def train_congestion_unit(config_path='configs/config.yaml',
                          data_path='./data',
                          checkpoint_dir='./checkpoints'):
    """
    Train congestion forecasting unit.
    
    Args:
        config_path: str, path to config file
        data_path: str, path to data directory
        checkpoint_dir: str, directory to save checkpoints
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    unit_config = config['units']['congestion']
    
    # Set device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    data = load_taxibj_data(data_path, unit_config['data_percent'])
    
    # Create datasets
    train_dataset = CongestionDataset(
        data,
        grid_size=unit_config['grid_size'],
        temporal_depth=unit_config['temporal_depth'],
        split='train'
    )
    val_dataset = CongestionDataset(
        data,
        grid_size=unit_config['grid_size'],
        temporal_depth=unit_config['temporal_depth'],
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
    model = CongestionModel(
        input_channels=1,
        grid_size=unit_config['grid_size'],
        output_dim=unit_config['output_dim']
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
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
            
            # Reshape for loss
            prediction_flat = prediction.permute(0, 3, 1, 2).contiguous()  # (batch, 2, 32, 32)
            prediction_flat = prediction_flat.view(-1, 2)  # (batch*32*32, 2)
            target_flat = batch_y.view(-1)  # (batch*32*32,)
            
            loss = criterion(prediction_flat, target_flat)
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
                prediction_flat = prediction.permute(0, 3, 1, 2).contiguous()
                prediction_flat = prediction_flat.view(-1, 2)
                target_flat = batch_y.view(-1)
                
                loss = criterion(prediction_flat, target_flat)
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
            }, os.path.join(checkpoint_dir, 'congestion_unit.pth'))
        else:
            patience_counter += 1
            if patience_counter >= unit_config['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    print("Training completed!")
    return model


if __name__ == "__main__":
    # For Kaggle notebook execution
    model = train_congestion_unit()

