"""
Anomaly Detection Unit
Architecture: Simple Autoencoder
- 3-layer encoder: [input → 256 → 128 → 64]
- 3-layer decoder: [64 → 128 → 256 → input]
- Classification head on bottleneck: [64 → 32 → 2]
- Output: 128-dimensional embedding
- Dataset: NGSIM
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import yaml


class AnomalyDataset(Dataset):
    """Dataset for anomaly detection."""
    
    def __init__(self, data, sequence_length=30, split='train', 
                 train_size=0.7, val_size=0.1):
        """
        Args:
            data: numpy array, shape (num_trajectories, max_length, features)
            sequence_length: int, fixed sequence length
            split: str, 'train', 'val', or 'test'
            train_size: float, proportion of data for training
            val_size: float, proportion of data for validation
        """
        self.sequence_length = sequence_length
        
        # Pad or truncate sequences to fixed length
        processed_data = []
        labels = []
        
        for traj in data:
            if len(traj) >= sequence_length:
                # Truncate
                seq = traj[:sequence_length]
            else:
                # Pad with zeros
                padding = np.zeros((sequence_length - len(traj), traj.shape[1]))
                seq = np.vstack([traj, padding])
            
            processed_data.append(seq)
            
            # Simple anomaly label (in practice, use actual labels)
            # For now, randomly assign labels for structure
            label = np.random.randint(0, 2)
            labels.append(label)
        
        processed_data = np.array(processed_data, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        # Split data
        total_samples = len(processed_data)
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
        
        self.sequences = processed_data[start_idx:end_idx]
        self.labels = labels[start_idx:end_idx]
        
        print(f"{split} set: {len(self.sequences)} samples")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.LongTensor([self.labels[idx]])[0]


class AnomalyAutoencoder(nn.Module):
    """Simple autoencoder for anomaly detection."""
    
    def __init__(self, input_dim, sequence_length=30):
        """
        Args:
            input_dim: int, dimension of input features
            sequence_length: int, sequence length
        """
        super(AnomalyAutoencoder, self).__init__()
        
        # Encoder: [input → 256 → 128 → 64]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim * sequence_length, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
        # Decoder: [64 → 128 → 256 → input]
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim * sequence_length)
        )
        
    def forward(self, x):
        """
        Args:
            x: torch.Tensor, shape (batch, sequence_length, input_dim)
        
        Returns:
            encoded: torch.Tensor, shape (batch, 64)
            decoded: torch.Tensor, shape (batch, sequence_length, input_dim)
        """
        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)  # (batch, sequence_length * input_dim)
        
        encoded = self.encoder(x_flat)  # (batch, 64)
        decoded_flat = self.decoder(encoded)  # (batch, sequence_length * input_dim)
        decoded = decoded_flat.view(batch_size, -1, x.size(-1))  # (batch, sequence_length, input_dim)
        
        return encoded, decoded


class AnomalyClassifier(nn.Module):
    """Classification head on bottleneck."""
    
    def __init__(self, bottleneck_dim=64, output_dim=128):
        """
        Args:
            bottleneck_dim: int, dimension of bottleneck (64)
            output_dim: int, output embedding dimension (128)
        """
        super(AnomalyClassifier, self).__init__()
        
        # Classification head: [64 → 32 → 2]
        self.classifier = nn.Sequential(
            nn.Linear(bottleneck_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
        
        # Projection to output embedding
        self.projection = nn.Linear(bottleneck_dim, output_dim)
        
    def forward(self, bottleneck):
        """
        Args:
            bottleneck: torch.Tensor, shape (batch, 64)
        
        Returns:
            embedding: torch.Tensor, shape (batch, output_dim)
            logits: torch.Tensor, shape (batch, 2)
        """
        embedding = self.projection(bottleneck)  # (batch, output_dim)
        logits = self.classifier(bottleneck)  # (batch, 2)
        
        return embedding, logits


class AnomalyModel(nn.Module):
    """Complete anomaly detection model."""
    
    def __init__(self, input_dim, sequence_length=30, output_dim=128):
        """
        Args:
            input_dim: int, dimension of input features
            sequence_length: int, sequence length
            output_dim: int, output embedding dimension
        """
        super(AnomalyModel, self).__init__()
        
        self.autoencoder = AnomalyAutoencoder(input_dim, sequence_length)
        self.classifier = AnomalyClassifier(bottleneck_dim=64, output_dim=output_dim)
        
    def forward(self, x, return_reconstruction=False):
        """
        Args:
            x: torch.Tensor, shape (batch, sequence_length, input_dim)
            return_reconstruction: bool, whether to return reconstruction
        
        Returns:
            embedding: torch.Tensor, shape (batch, output_dim)
            logits: torch.Tensor, shape (batch, 2)
            (optional) reconstruction: torch.Tensor, shape (batch, sequence_length, input_dim)
        """
        encoded, decoded = self.autoencoder(x)
        embedding, logits = self.classifier(encoded)
        
        if return_reconstruction:
            return embedding, logits, decoded
        return embedding, logits


def load_ngsim_data(data_path, data_percent=15):
    """
    Load NGSIM dataset.
    For Kaggle, this would load from Kaggle datasets.
    
    Args:
        data_path: str, path to data file
        data_percent: int, percentage of data to use
    
    Returns:
        numpy array: trajectory data
    """
    print(f"Loading NGSIM dataset...")
    print(f"Using {data_percent}% of data")
    
    # Dummy data generation for structure
    num_trajectories = int(50000 * data_percent / 100)  # ~7.5k trajectories for 15%
    max_length = 100
    num_features = 4  # x, y, speed, heading
    
    # Generate trajectories with variable lengths
    trajectories = []
    for _ in range(num_trajectories):
        length = np.random.randint(30, max_length)
        traj = np.random.randn(length, num_features).astype(np.float32)
        trajectories.append(traj)
    
    print(f"Loaded {len(trajectories)} trajectories")
    
    return trajectories


def train_anomaly_unit(config_path='configs/config.yaml',
                       data_path='./data',
                       checkpoint_dir='./checkpoints'):
    """
    Train anomaly detection unit.
    Two-phase training: autoencoder first, then classifier.
    
    Args:
        config_path: str, path to config file
        data_path: str, path to data directory
        checkpoint_dir: str, directory to save checkpoints
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    unit_config = config['units']['anomaly']
    
    # Set device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    trajectories = load_ngsim_data(data_path, unit_config['data_percent'])
    
    # Create datasets
    train_dataset = AnomalyDataset(
        trajectories,
        sequence_length=unit_config['sequence_length'],
        split='train'
    )
    val_dataset = AnomalyDataset(
        trajectories,
        sequence_length=unit_config['sequence_length'],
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
    model = AnomalyModel(
        input_dim=input_dim,
        sequence_length=unit_config['sequence_length'],
        output_dim=unit_config['output_dim']
    ).to(device)
    
    # Phase 1: Train autoencoder
    print("\n=== Phase 1: Training Autoencoder ===")
    criterion_ae = nn.MSELoss()
    optimizer_ae = optim.Adam(model.autoencoder.parameters(), lr=unit_config['learning_rate'])
    
    best_val_loss_ae = float('inf')
    patience_counter_ae = 0
    
    for epoch in range(unit_config['autoencoder_epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            
            optimizer_ae.zero_grad()
            encoded, decoded = model.autoencoder(batch_x)
            loss = criterion_ae(decoded, batch_x)
            loss.backward()
            optimizer_ae.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                encoded, decoded = model.autoencoder(batch_x)
                loss = criterion_ae(decoded, batch_x)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{unit_config['autoencoder_epochs']}: "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss_ae:
            best_val_loss_ae = val_loss
            patience_counter_ae = 0
        else:
            patience_counter_ae += 1
            if patience_counter_ae >= unit_config['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Phase 2: Train classifier
    print("\n=== Phase 2: Training Classifier ===")
    criterion_cls = nn.CrossEntropyLoss()
    optimizer_cls = optim.Adam(model.classifier.parameters(), lr=unit_config['learning_rate'])
    
    # Freeze autoencoder
    for param in model.autoencoder.parameters():
        param.requires_grad = False
    
    best_val_loss_cls = float('inf')
    patience_counter_cls = 0
    
    for epoch in range(unit_config['classifier_epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer_cls.zero_grad()
            embedding, logits = model(batch_x)
            loss = criterion_cls(logits, batch_y)
            loss.backward()
            optimizer_cls.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                embedding, logits = model(batch_x)
                loss = criterion_cls(logits, batch_y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{unit_config['classifier_epochs']}: "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss_cls:
            best_val_loss_cls = val_loss
            patience_counter_cls = 0
            
            # Save checkpoint
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss
            }, os.path.join(checkpoint_dir, 'anomaly_unit.pth'))
        else:
            patience_counter_cls += 1
            if patience_counter_cls >= unit_config['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    print("Training completed!")
    return model


if __name__ == "__main__":
    # For Kaggle notebook execution
    model = train_anomaly_unit()

