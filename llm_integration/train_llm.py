"""
LLM Training Script
Trains the integrated model using cached unit embeddings.
Units are frozen (trained separately on Kaggle).
Only the LLM part is trained.
Uses LoRA for efficient fine-tuning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import os
import sys
import yaml
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_integration.aggregate_model import AggregateModel, load_aggregate_model
from utils.metrics import get_task_metric
from utils.checkpoints import save_integrated_checkpoint
from utils.frozen_units import load_frozen_units


class CachedEmbeddingDataset(Dataset):
    """Dataset for cached unit embeddings."""
    
    def __init__(self, cache_path, task_name):
        """
        Args:
            cache_path: str, path to HDF5 cache file
            task_name: str, task name ('traffic_flow', 'congestion', 'anomaly')
        """
        self.cache_path = cache_path
        self.task_name = task_name
        
        # Load cached embeddings
        with h5py.File(cache_path, 'r') as f:
            self.embeddings = f[f'{task_name}/embeddings'][:]
            self.ground_truth = f[f'{task_name}/ground_truth'][:]
            self.task_ids = f[f'{task_name}/task_ids'][:]
        
        print(f"Loaded {len(self.embeddings)} cached embeddings for {task_name}")
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        embedding = torch.FloatTensor(self.embeddings[idx])
        ground_truth = torch.FloatTensor(self.ground_truth[idx])
        task_id = int(self.task_ids[idx])
        
        return embedding, task_id, ground_truth


class CombinedDataset(Dataset):
    """Combined dataset for all tasks."""
    
    def __init__(self, cache_dir, tasks=['traffic_flow', 'congestion', 'anomaly']):
        """
        Args:
            cache_dir: str, directory containing cache files
            tasks: list, list of task names
        """
        self.tasks = tasks
        self.task_to_id = {task: i for i, task in enumerate(tasks)}
        
        # Load all task datasets
        self.data = []
        for task in tasks:
            cache_path = os.path.join(cache_dir, f'{task}_embeddings.h5')
            if os.path.exists(cache_path):
                dataset = CachedEmbeddingDataset(cache_path, task)
                for i in range(len(dataset)):
                    embedding, _, ground_truth = dataset[i]
                    task_id = self.task_to_id[task]
                    self.data.append((embedding, task_id, ground_truth))
        
        print(f"Combined dataset: {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def train_llm(config_path='configs/config.yaml',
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
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    llm_config = config['llm']
    
    # Set device
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Verify unit checkpoints exist (units should be trained on Kaggle first)
    print("\n" + "=" * 60)
    print("Verifying Unit Checkpoints")
    print("=" * 60)
    unit_checkpoints = {
        'traffic_flow': os.path.join(unit_checkpoint_dir, 'traffic_flow_unit.pth'),
        'congestion': os.path.join(unit_checkpoint_dir, 'congestion_unit.pth'),
        'anomaly': os.path.join(unit_checkpoint_dir, 'anomaly_unit.pth')
    }
    
    for task_name, checkpoint_path in unit_checkpoints.items():
        if os.path.exists(checkpoint_path):
            print(f"✓ {task_name} checkpoint found: {checkpoint_path}")
        else:
            print(f"✗ {task_name} checkpoint NOT found: {checkpoint_path}")
            print(f"  Warning: Units must be trained on Kaggle first!")
    
    # Load frozen units (for verification - embeddings should be pre-cached)
    print("\n" + "=" * 60)
    print("Loading Frozen Units (for verification)")
    print("=" * 60)
    frozen_units = load_frozen_units(
        checkpoint_dir=unit_checkpoint_dir,
        config_path=config_path
    )
    print("Units loaded and frozen. They will NOT be trained.")
    
    # Load LLM model
    print("\n" + "=" * 60)
    print("Loading LLM Model")
    print("=" * 60)
    if resume_from:
        model = load_aggregate_model(
            resume_from, 
            config_path, 
            use_lora=llm_config['use_lora'],
            lora_rank=llm_config['lora_rank']
        )
    else:
        model = AggregateModel(config_path)
        if llm_config['use_lora']:
            model.apply_lora(llm_config['lora_rank'])
    
    model = model.to(device)
    
    # Verify that unit parameters are not in the model (they should be separate)
    print("\nModel structure:")
    print(f"  - LLM parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)} trainable")
    print(f"  - Units are separate and frozen (not part of this model)")
    
    # Create dataset
    dataset = CombinedDataset(cache_dir)
    
    # Split into train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=llm_config['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers']
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=llm_config['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers']
    )
    
    # Loss functions for each task
    loss_functions = {
        'traffic_flow': nn.MSELoss(),
        'congestion': nn.CrossEntropyLoss(),
        'anomaly': nn.CrossEntropyLoss()
    }
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=llm_config['learning_rate']
    )
    
    # Mixed precision training
    scaler = torch.cuda.amp.GradScaler() if llm_config['use_fp16'] else None
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(llm_config['epochs']):
        print(f"\n=== Epoch {epoch+1}/{llm_config['epochs']} ===")
        
        # Training
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        for step, (embeddings, task_ids, ground_truth) in enumerate(tqdm(train_loader)):
            embeddings = embeddings.to(device)
            task_ids = task_ids.to(device)
            ground_truth = ground_truth.to(device)
            
            # Forward pass with mixed precision
            if llm_config['use_fp16'] and scaler:
                with torch.cuda.amp.autocast():
                    outputs, _ = model(embeddings, task_ids)
                    
                    # Compute loss based on task
                    losses = []
                    for i in range(len(task_ids)):
                        task_id = task_ids[i].item()
                        if task_id == 0:  # Traffic flow
                            loss = loss_functions['traffic_flow'](
                                outputs[i:i+1], ground_truth[i:i+1]
                            )
                        elif task_id == 1:  # Congestion
                            # Reshape for cross-entropy
                            output_flat = outputs[i:i+1].view(-1, 2)
                            target_flat = ground_truth[i:i+1].long().view(-1)
                            loss = loss_functions['congestion'](output_flat, target_flat)
                        else:  # Anomaly
                            loss = loss_functions['anomaly'](
                                outputs[i:i+1], ground_truth[i:i+1].long()
                            )
                        losses.append(loss)
                    
                    loss = torch.stack(losses).mean()
                    loss = loss / llm_config['gradient_accumulation_steps']
                
                scaler.scale(loss).backward()
                
                if (step + 1) % llm_config['gradient_accumulation_steps'] == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                outputs, _ = model(embeddings, task_ids)
                
                losses = []
                for i in range(len(task_ids)):
                    task_id = task_ids[i].item()
                    if task_id == 0:
                        loss = loss_functions['traffic_flow'](
                            outputs[i:i+1], ground_truth[i:i+1]
                        )
                    elif task_id == 1:
                        output_flat = outputs[i:i+1].view(-1, 2)
                        target_flat = ground_truth[i:i+1].long().view(-1)
                        loss = loss_functions['congestion'](output_flat, target_flat)
                    else:
                        loss = loss_functions['anomaly'](
                            outputs[i:i+1], ground_truth[i:i+1].long()
                        )
                    losses.append(loss)
                
                loss = torch.stack(losses).mean()
                loss = loss / llm_config['gradient_accumulation_steps']
                loss.backward()
                
                if (step + 1) % llm_config['gradient_accumulation_steps'] == 0:
                    optimizer.step()
                    optimizer.zero_grad()
            
            train_loss += loss.item() * llm_config['gradient_accumulation_steps']
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_metrics = {'traffic_flow': [], 'congestion': [], 'anomaly': []}
        
        with torch.no_grad():
            for embeddings, task_ids, ground_truth in tqdm(val_loader):
                embeddings = embeddings.to(device)
                task_ids = task_ids.to(device)
                ground_truth = ground_truth.to(device)
                
                outputs, _ = model(embeddings, task_ids)
                
                # Compute loss and metrics
                for i in range(len(task_ids)):
                    task_id = task_ids[i].item()
                    task_name = ['traffic_flow', 'congestion', 'anomaly'][task_id]
                    
                    if task_id == 0:
                        loss = loss_functions['traffic_flow'](
                            outputs[i:i+1], ground_truth[i:i+1]
                        )
                        metric_fn = get_task_metric('traffic_flow')
                        metric = metric_fn(outputs[i:i+1], ground_truth[i:i+1])
                    elif task_id == 1:
                        output_flat = outputs[i:i+1].view(-1, 2)
                        target_flat = ground_truth[i:i+1].long().view(-1)
                        loss = loss_functions['congestion'](output_flat, target_flat)
                        metric_fn = get_task_metric('congestion')
                        metric = metric_fn(outputs[i:i+1], ground_truth[i:i+1])
                    else:
                        loss = loss_functions['anomaly'](
                            outputs[i:i+1], ground_truth[i:i+1].long()
                        )
                        metric_fn = get_task_metric('anomaly')
                        metric = metric_fn(outputs[i:i+1], ground_truth[i:i+1].long())
                    
                    val_loss += loss.item()
                    val_metrics[task_name].append(metric)
        
        val_loss /= len(val_loader)
        
        # Compute average metrics
        avg_metrics = {}
        for task_name, metrics in val_metrics.items():
            if metrics:
                avg_metrics[task_name] = np.mean(metrics)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"Val Metrics: {avg_metrics}")
        
        # Save checkpoint
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Load unit state dicts from checkpoints (units are frozen, not trained)
        units_dict = {}
        for task_name, checkpoint_path in unit_checkpoints.items():
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                units_dict[task_name] = checkpoint.get('model_state_dict', checkpoint)
        
        save_integrated_checkpoint(
            units_dict,  # Unit checkpoints (for reference, not trained)
            model.state_dict(),  # LLM state dict (this is what's being trained)
            {},  # Task heads are part of model
            epoch + 1,
            {'val_loss': val_loss, **avg_metrics},
            checkpoint_dir
        )
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"New best validation loss: {best_val_loss:.4f}")
    
    print("\nTraining completed!")
    return model


if __name__ == "__main__":
    # For Kaggle notebook execution
    model = train_llm()

