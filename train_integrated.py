"""
Script to train the integrated LLM model.
For Kaggle notebook execution.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_integration.train_llm import train_llm


def train_integrated_model(config_path='configs/config.yaml',
                           cache_dir='./cache',
                           checkpoint_dir='./checkpoints',
                           unit_checkpoint_dir='./checkpoints',
                           resume_from=None):
    """
    Train integrated LLM model.
    
    Units are trained separately on Kaggle and loaded as frozen models.
    Only the LLM part is trained.
    
    Args:
        config_path: str, path to config file
        cache_dir: str, directory containing cached embeddings
        checkpoint_dir: str, directory to save LLM checkpoints
        unit_checkpoint_dir: str, directory containing unit checkpoints (from Kaggle)
        resume_from: str, optional path to checkpoint to resume from
    """
    print("=" * 60)
    print("Training Integrated LLM Model")
    print("=" * 60)
    print("Note: Units are frozen (trained separately on Kaggle)")
    print("Only the LLM part will be trained.")
    print("=" * 60)
    
    model = train_llm(
        config_path=config_path,
        cache_dir=cache_dir,
        checkpoint_dir=checkpoint_dir,
        unit_checkpoint_dir=unit_checkpoint_dir,
        resume_from=resume_from
    )
    
    print("\n" + "=" * 60)
    print("Integrated Model Training Completed!")
    print("=" * 60)
    print(f"Checkpoints saved to: {checkpoint_dir}")
    
    return model


if __name__ == "__main__":
    # For Kaggle notebook execution
    model = train_integrated_model()

