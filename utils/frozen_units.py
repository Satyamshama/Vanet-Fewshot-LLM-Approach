"""
Utility for loading and using frozen unit models.
Units are trained separately on Kaggle, and their checkpoints are loaded here.
All units are kept frozen during LLM training.
"""

import torch
import torch.nn as nn
import os
import yaml
from pathlib import Path

# Import unit models
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from units.traffic_flow import TrafficFlowModel
from units.congestion import CongestionModel
from units.anomaly import AnomalyModel
from utils.checkpoints import load_checkpoint


class FrozenUnits(nn.Module):
    """
    Container for frozen unit models.
    Units are loaded from checkpoints and kept frozen.
    """
    
    def __init__(self, checkpoint_dir='./checkpoints', config_path='configs/config.yaml'):
        """
        Args:
            checkpoint_dir: str, directory containing unit checkpoints
            config_path: str, path to config file
        """
        super(FrozenUnits, self).__init__()
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.checkpoint_dir = checkpoint_dir
        
        # Initialize unit models (will be loaded from checkpoints)
        self.traffic_flow_unit = None
        self.congestion_unit = None
        self.anomaly_unit = None
        
        # Load units from checkpoints
        self._load_units()
        
        # Freeze all units
        self._freeze_units()
    
    def _load_units(self):
        """Load unit models from checkpoints."""
        device = torch.device(
            self.config.get('device', 'cuda') 
            if torch.cuda.is_available() else 'cpu'
        )
        
        # Load Traffic Flow Unit
        traffic_config = self.config['units']['traffic_flow']
        traffic_checkpoint_path = os.path.join(
            self.checkpoint_dir, 'traffic_flow_unit.pth'
        )
        
        if os.path.exists(traffic_checkpoint_path):
            print(f"Loading Traffic Flow Unit from {traffic_checkpoint_path}")
            checkpoint = load_checkpoint(traffic_checkpoint_path, device)
            
            # Create model (need to know input_dim - use placeholder for now)
            # In practice, this should be saved in checkpoint or config
            input_dim = 325  # Default for PEMS-BAY, adjust as needed
            self.traffic_flow_unit = TrafficFlowModel(
                input_dim=input_dim,
                hidden_dim=traffic_config['hidden_dim'],
                num_layers=traffic_config['num_layers'],
                output_dim=traffic_config['output_dim']
            ).to(device)
            
            self.traffic_flow_unit.load_state_dict(checkpoint['model_state_dict'])
            print("Traffic Flow Unit loaded successfully")
        else:
            print(f"Warning: Traffic Flow Unit checkpoint not found at {traffic_checkpoint_path}")
        
        # Load Congestion Unit
        congestion_config = self.config['units']['congestion']
        congestion_checkpoint_path = os.path.join(
            self.checkpoint_dir, 'congestion_unit.pth'
        )
        
        if os.path.exists(congestion_checkpoint_path):
            print(f"Loading Congestion Unit from {congestion_checkpoint_path}")
            checkpoint = load_checkpoint(congestion_checkpoint_path, device)
            
            self.congestion_unit = CongestionModel(
                input_channels=1,
                grid_size=congestion_config['grid_size'],
                output_dim=congestion_config['output_dim']
            ).to(device)
            
            self.congestion_unit.load_state_dict(checkpoint['model_state_dict'])
            print("Congestion Unit loaded successfully")
        else:
            print(f"Warning: Congestion Unit checkpoint not found at {congestion_checkpoint_path}")
        
        # Load Anomaly Unit
        anomaly_config = self.config['units']['anomaly']
        anomaly_checkpoint_path = os.path.join(
            self.checkpoint_dir, 'anomaly_unit.pth'
        )
        
        if os.path.exists(anomaly_checkpoint_path):
            print(f"Loading Anomaly Unit from {anomaly_checkpoint_path}")
            checkpoint = load_checkpoint(anomaly_checkpoint_path, device)
            
            # Need to know input_dim - use placeholder
            input_dim = 4  # Default for NGSIM, adjust as needed
            self.anomaly_unit = AnomalyModel(
                input_dim=input_dim,
                sequence_length=anomaly_config['sequence_length'],
                output_dim=anomaly_config['output_dim']
            ).to(device)
            
            self.anomaly_unit.load_state_dict(checkpoint['model_state_dict'])
            print("Anomaly Unit loaded successfully")
        else:
            print(f"Warning: Anomaly Unit checkpoint not found at {anomaly_checkpoint_path}")
    
    def _freeze_units(self):
        """Freeze all unit parameters."""
        if self.traffic_flow_unit is not None:
            for param in self.traffic_flow_unit.parameters():
                param.requires_grad = False
            self.traffic_flow_unit.eval()
            print("Traffic Flow Unit frozen")
        
        if self.congestion_unit is not None:
            for param in self.congestion_unit.parameters():
                param.requires_grad = False
            self.congestion_unit.eval()
            print("Congestion Unit frozen")
        
        if self.anomaly_unit is not None:
            for param in self.anomaly_unit.parameters():
                param.requires_grad = False
            self.anomaly_unit.eval()
            print("Anomaly Unit frozen")
    
    def get_embedding(self, x, task_name):
        """
        Get embedding from frozen unit.
        
        Args:
            x: torch.Tensor, input data (format depends on task)
            task_name: str, one of ['traffic_flow', 'congestion', 'anomaly']
        
        Returns:
            torch.Tensor: 128-dimensional embedding
        """
        with torch.no_grad():
            if task_name == 'traffic_flow' and self.traffic_flow_unit is not None:
                embedding, _ = self.traffic_flow_unit(x)
                return embedding
            elif task_name == 'congestion' and self.congestion_unit is not None:
                embedding, _ = self.congestion_unit(x)
                return embedding
            elif task_name == 'anomaly' and self.anomaly_unit is not None:
                embedding, _ = self.anomaly_unit(x)
                return embedding
            else:
                raise ValueError(f"Unit for task '{task_name}' not loaded or not available")
    
    def forward(self, x, task_name):
        """
        Forward pass through frozen unit.
        
        Args:
            x: torch.Tensor, input data
            task_name: str, task name
        
        Returns:
            torch.Tensor: embedding
        """
        return self.get_embedding(x, task_name)


def load_frozen_units(checkpoint_dir='./checkpoints', config_path='configs/config.yaml'):
    """
    Load frozen unit models from checkpoints.
    
    Args:
        checkpoint_dir: str, directory containing unit checkpoints
        config_path: str, path to config file
    
    Returns:
        FrozenUnits: frozen unit models
    """
    return FrozenUnits(checkpoint_dir=checkpoint_dir, config_path=config_path)

