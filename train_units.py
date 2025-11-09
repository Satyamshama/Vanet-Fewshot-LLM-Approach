"""
Script to train all units sequentially.
For Kaggle notebook execution.
"""

import os
import sys
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from units.traffic_flow import train_traffic_flow_unit
from units.congestion import train_congestion_unit
from units.anomaly import train_anomaly_unit


def train_all_units(config_path='configs/config.yaml',
                   data_path='./data',
                   checkpoint_dir='./checkpoints'):
    """
    Train all three units sequentially.
    
    Args:
        config_path: str, path to config file
        data_path: str, path to data directory
        checkpoint_dir: str, directory to save checkpoints
    """
    print("=" * 60)
    print("Training All Units")
    print("=" * 60)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Train Traffic Flow Unit
    print("\n" + "=" * 60)
    print("Unit 1: Traffic Flow Forecasting")
    print("=" * 60)
    traffic_model = train_traffic_flow_unit(
        config_path=config_path,
        data_path=data_path,
        checkpoint_dir=checkpoint_dir
    )
    
    # Train Congestion Unit
    print("\n" + "=" * 60)
    print("Unit 2: Congestion Forecasting")
    print("=" * 60)
    congestion_model = train_congestion_unit(
        config_path=config_path,
        data_path=data_path,
        checkpoint_dir=checkpoint_dir
    )
    
    # Train Anomaly Unit
    print("\n" + "=" * 60)
    print("Unit 3: Anomaly Detection")
    print("=" * 60)
    anomaly_model = train_anomaly_unit(
        config_path=config_path,
        data_path=data_path,
        checkpoint_dir=checkpoint_dir
    )
    
    print("\n" + "=" * 60)
    print("All Units Training Completed!")
    print("=" * 60)
    print(f"Checkpoints saved to: {checkpoint_dir}")
    
    return {
        'traffic_flow': traffic_model,
        'congestion': congestion_model,
        'anomaly': anomaly_model
    }


if __name__ == "__main__":
    # For Kaggle notebook execution
    models = train_all_units()

