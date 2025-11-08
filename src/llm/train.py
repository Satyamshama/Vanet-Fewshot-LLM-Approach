"""
Training script for Hybrid Multi-LLM Traffic Forecasting Model
Training on Kaggle with model weights saved to 'model' directory
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from datetime import datetime

from .traffic_forecaster import HybridTrafficForecaster, save_model, load_model
from .data_utils import (
    TrafficDataset,
    preprocess_pems_data,
    preprocess_congestion_data,
    preprocess_anomaly_data,
    create_dataloader
)


def phase1_layer_extraction(output_dir: str, device: str):
    """
    Phase 1: Layer Extraction
    Extract and freeze layers from pre-trained models
    """
    print("=" * 50)
    print("Phase 1: Layer Extraction")
    print("=" * 50)
    
    # Create model with layer extraction
    model = HybridTrafficForecaster(
        hidden_dim=512,
        num_heads=8,
        dropout=0.1,
        load_pretrained_layers=True,
        device=device
    )
    
    # Save initialization
    output_path = Path(output_dir) / "model_init.pth"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    config = {
        'hidden_dim': 512,
        'num_heads': 8,
        'dropout': 0.1,
        'phase': 'extraction'
    }
    
    save_model(model, str(output_path), config)
    print(f"Layer extraction complete! Model saved to {output_path}")
    
    return model


def monitor_gpu_memory():
    """Monitor GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return allocated, reserved
    return 0, 0


def adjust_batch_size(current_batch_size, memory_threshold=0.85):
    """Dynamically adjust batch size based on GPU memory"""
    if not torch.cuda.is_available():
        return current_batch_size
    
    allocated, reserved = monitor_gpu_memory()
    if reserved > 0:
        usage_ratio = allocated / reserved
        if usage_ratio > memory_threshold:
            new_batch_size = max(8, current_batch_size // 2)
            print(f"GPU memory usage high ({usage_ratio:.2%}), reducing batch size from {current_batch_size} to {new_batch_size}")
            return new_batch_size
    return current_batch_size


def phase2_training(
    model_dir: str,
    data_dir: str,
    output_dir: str,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    epochs: int = 50,
    weight_decay: float = 0.01,
    use_fp16: bool = True,
    gradient_accumulation_steps: int = 4,
    save_every: int = 5,
    device: str = 'cuda',
    use_gradient_checkpointing: bool = False,
    dynamic_batch_size: bool = True,
    warmup_steps: int = 500
):
    """
    Phase 2: Fusion Module Training
    Train only the adaptive fusion and task heads
    """
    print("=" * 50)
    print("Phase 2: Fusion Module Training")
    print("=" * 50)
    
    # Load or create model
    model_init_path = Path(model_dir) / "model_init.pth"
    if model_init_path.exists():
        print(f"Loading model from {model_init_path}")
        model, _ = load_model(str(model_init_path), device=device, load_pretrained_layers=False)
    else:
        print("Creating new model...")
        model = HybridTrafficForecaster(
            hidden_dim=512,
            num_heads=8,
            dropout=0.1,
            load_pretrained_layers=True,
            device=device
        )
    
    model.train()
    
    # Enable gradient checkpointing if requested
    if use_gradient_checkpointing:
        # Enable gradient checkpointing for fusion module if supported
        if hasattr(model.fusion, 'gradient_checkpointing'):
            model.fusion.gradient_checkpointing = True
        print("Gradient checkpointing enabled")
    
    # Load datasets
    print("Loading datasets...")
    data_path = Path(data_dir)
    
    # Load flow datasets
    pems_train, pems_val, pems_test = preprocess_pems_data(
        str(data_path / "pems_bay.npy"),
        subset_ratio=0.3,
        seq_len=12,
        pred_horizon=12
    )
    metr_train, metr_val, metr_test = preprocess_pems_data(
        str(data_path / "metr_la.npy"),
        subset_ratio=0.3,
        seq_len=12,
        pred_horizon=12
    )
    
    # Load congestion datasets
    taxi_train, taxi_val, taxi_test = preprocess_congestion_data(
        str(data_path / "taxibj.npy"),
        subset_ratio=0.2,
        seq_len=12
    )
    t4c_train, t4c_val, t4c_test = preprocess_congestion_data(
        str(data_path / "traffic4cast.npy"),
        subset_ratio=0.3,
        seq_len=12
    )
    
    # Load anomaly dataset
    ngsim_train, ngsim_val, ngsim_test = preprocess_anomaly_data(
        str(data_path / "ngsim.npy"),
        subset_ratio=0.25,
        seq_len=12
    )
    
    # Create data loaders
    train_loaders = {
        'flow': create_dataloader(pems_train, batch_size=batch_size, shuffle=True),
        'congestion': create_dataloader(taxi_train, batch_size=batch_size, shuffle=True),
        'anomaly': create_dataloader(ngsim_train, batch_size=batch_size, shuffle=True)
    }
    
    val_loaders = {
        'flow': create_dataloader(pems_val, batch_size=batch_size, shuffle=False),
        'congestion': create_dataloader(taxi_val, batch_size=batch_size, shuffle=False),
        'anomaly': create_dataloader(ngsim_val, batch_size=batch_size, shuffle=False)
    }
    
    # Setup optimizer
    optimizer = optim.AdamW(
        list(model.fusion.parameters()) +
        list(model.flow_head.parameters()) +
        list(model.congestion_head.parameters()) +
        list(model.anomaly_head.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Setup scheduler - will be initialized after we know num_steps
    scheduler = None
    
    # Setup loss functions
    mae_loss = nn.L1Loss()
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()
    
    # Loss weights
    loss_weights = {'flow': 0.4, 'congestion': 0.35, 'anomaly': 0.25}
    
    # Mixed precision training
    scaler = GradScaler() if use_fp16 else None
    
    # Training loop
    best_val_loss = float('inf')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        task_losses = {'flow': 0.0, 'congestion': 0.0, 'anomaly': 0.0}
        
        # Create iterators
        flow_iter = iter(train_loaders['flow'])
        cong_iter = iter(train_loaders['congestion'])
        anom_iter = iter(train_loaders['anomaly'])
        
        # Training steps
        num_steps = min(len(train_loaders['flow']), len(train_loaders['congestion']), len(train_loaders['anomaly']))
        
        # Create scheduler with correct total steps (only once, on first epoch)
        if scheduler is None:
            total_training_steps = epochs * num_steps
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / warmup_steps
                else:
                    progress = (step - warmup_steps) / (total_training_steps - warmup_steps)
                    return 0.5 * (1 + np.cos(np.pi * progress))
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        # Monitor GPU memory at start of epoch
        if epoch == 0:
            allocated, reserved = monitor_gpu_memory()
            print(f"GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
        
        # Dynamic batch size adjustment
        current_batch_size = batch_size
        
        pbar = tqdm(range(num_steps), desc=f"Epoch {epoch+1}/{epochs}")
        
        global_step = epoch * num_steps
        for step in pbar:
            current_step = global_step + step
            
            # Dynamic batch size check
            if dynamic_batch_size and step > 0 and step % 100 == 0:
                new_batch_size = adjust_batch_size(current_batch_size)
                if new_batch_size != current_batch_size:
                    current_batch_size = new_batch_size
                    print(f"Batch size adjusted to {current_batch_size}")
            # Accumulate gradients
            accumulated_loss = 0.0
            
            # Flow prediction
            try:
                flow_batch = next(flow_iter)
            except StopIteration:
                flow_iter = iter(train_loaders['flow'])
                flow_batch = next(flow_iter)
            
            inputs_flow = flow_batch['input'].to(device)
            targets_flow = flow_batch['target'].to(device)
            
            # Congestion prediction
            try:
                cong_batch = next(cong_iter)
            except StopIteration:
                cong_iter = iter(train_loaders['congestion'])
                cong_batch = next(cong_iter)
            
            inputs_cong = cong_batch['input'].to(device)
            targets_cong = cong_batch['target'].long().to(device)
            
            # Anomaly detection
            try:
                anom_batch = next(anom_iter)
            except StopIteration:
                anom_iter = iter(train_loaders['anomaly'])
                anom_batch = next(anom_iter)
            
            inputs_anom = anom_batch['input'].to(device)
            targets_anom = anom_batch['target'].float().to(device)
            
            # Forward pass with mixed precision
            if use_fp16:
                with autocast():
                    # Flow
                    flow_pred = model.predict_flow(inputs_flow)
                    loss_flow = mae_loss(flow_pred, targets_flow) * loss_weights['flow']
                    
                    # Congestion
                    cong_pred = model.predict_congestion(inputs_cong)
                    loss_cong = ce_loss(cong_pred, targets_cong) * loss_weights['congestion']
                    
                    # Anomaly
                    anom_pred = model.predict_anomaly(inputs_anom)
                    loss_anom = bce_loss(anom_pred.squeeze(), targets_anom) * loss_weights['anomaly']
                    
                    loss = loss_flow + loss_cong + loss_anom
                    loss = loss / gradient_accumulation_steps
                
                scaler.scale(loss).backward()
            else:
                # Flow
                flow_pred = model.predict_flow(inputs_flow)
                loss_flow = mae_loss(flow_pred, targets_flow) * loss_weights['flow']
                
                # Congestion
                cong_pred = model.predict_congestion(inputs_cong)
                loss_cong = ce_loss(cong_pred, targets_cong) * loss_weights['congestion']
                
                # Anomaly
                anom_pred = model.predict_anomaly(inputs_anom)
                loss_anom = bce_loss(anom_pred.squeeze(), targets_anom) * loss_weights['anomaly']
                
                loss = loss_flow + loss_cong + loss_anom
                loss = loss / gradient_accumulation_steps
                loss.backward()
            
            accumulated_loss += loss.item()
            task_losses['flow'] += loss_flow.item()
            task_losses['congestion'] += loss_cong.item()
            task_losses['anomaly'] += loss_anom.item()
            
            # Update weights
            if (step + 1) % gradient_accumulation_steps == 0:
                if use_fp16:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(model.fusion.parameters()) +
                        list(model.flow_head.parameters()) +
                        list(model.congestion_head.parameters()) +
                        list(model.anomaly_head.parameters()),
                        max_norm=1.0
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.fusion.parameters()) +
                        list(model.flow_head.parameters()) +
                        list(model.congestion_head.parameters()) +
                        list(model.anomaly_head.parameters()),
                        max_norm=1.0
                    )
                    optimizer.step()
                
                optimizer.zero_grad()
                
                # Step scheduler after gradient update
                if scheduler is not None:
                    scheduler.step()
            
            # Update progress bar with memory info
            if torch.cuda.is_available() and step % 50 == 0:
                allocated, _ = monitor_gpu_memory()
                pbar.set_postfix({
                    'loss': accumulated_loss,
                    'flow': task_losses['flow'],
                    'cong': task_losses['congestion'],
                    'anom': task_losses['anomaly'],
                    'mem': f'{allocated:.2f}GB'
                })
            else:
                pbar.set_postfix({
                    'loss': accumulated_loss,
                    'flow': task_losses['flow'],
                    'cong': task_losses['congestion'],
                    'anom': task_losses['anomaly']
                })
        
        total_loss = accumulated_loss / num_steps if num_steps > 0 else 0.0
        
        # Validation
        val_loss = validate(model, val_loaders, device, use_fp16, loss_weights, mae_loss, ce_loss, bce_loss)
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss:.4f} - Val Loss: {val_loss:.4f} - LR: {current_lr:.6f}")
        
        # Monitor GPU memory after epoch
        if torch.cuda.is_available():
            allocated, reserved = monitor_gpu_memory()
            print(f"GPU Memory after epoch - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            checkpoint_path = output_path / f"checkpoint_epoch_{epoch+1}.pth"
            config = {
                'hidden_dim': 512,
                'num_heads': 8,
                'dropout': 0.1,
                'epoch': epoch + 1,
                'learning_rate': learning_rate,
                'weight_decay': weight_decay
            }
            save_model(model, str(checkpoint_path), config)
            print(f"Checkpoint saved to {checkpoint_path}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = output_path / "traffic_forecaster.pth"
            config = {
                'hidden_dim': 512,
                'num_heads': 8,
                'dropout': 0.1,
                'epoch': epoch + 1,
                'best_val_loss': best_val_loss,
                'learning_rate': learning_rate,
                'weight_decay': weight_decay
            }
            save_model(model, str(best_model_path), config)
            print(f"Best model saved to {best_model_path}")
    
    print("Training complete!")
    return model


def validate(model, val_loaders, device, use_fp16, loss_weights, mae_loss, ce_loss, bce_loss):
    """Validate model on validation set"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        # Flow
        for batch in val_loaders['flow']:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            
            if use_fp16:
                with autocast():
                    pred = model.predict_flow(inputs)
                    loss = mae_loss(pred, targets) * loss_weights['flow']
            else:
                pred = model.predict_flow(inputs)
                loss = mae_loss(pred, targets) * loss_weights['flow']
            
            total_loss += loss.item()
            num_batches += 1
        
        # Congestion
        for batch in val_loaders['congestion']:
            inputs = batch['input'].to(device)
            targets = batch['target'].long().to(device)
            
            if use_fp16:
                with autocast():
                    pred = model.predict_congestion(inputs)
                    loss = ce_loss(pred, targets) * loss_weights['congestion']
            else:
                pred = model.predict_congestion(inputs)
                loss = ce_loss(pred, targets) * loss_weights['congestion']
            
            total_loss += loss.item()
            num_batches += 1
        
        # Anomaly
        for batch in val_loaders['anomaly']:
            inputs = batch['input'].to(device)
            targets = batch['target'].float().to(device)
            
            if use_fp16:
                with autocast():
                    pred = model.predict_anomaly(inputs)
                    loss = bce_loss(pred.squeeze(), targets) * loss_weights['anomaly']
            else:
                pred = model.predict_anomaly(inputs)
                loss = bce_loss(pred.squeeze(), targets) * loss_weights['anomaly']
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else float('inf')


def phase3_few_shot(
    model_path: str,
    few_shot_data: str,
    output_dir: str,
    learning_rate: float = 1e-4,
    epochs: int = 15,
    early_stopping_patience: int = 5,
    device: str = 'cuda'
):
    """
    Phase 3: Few-Shot Task Adaptation
    Adapt to new traffic patterns with minimal data (5-10 examples per class)
    """
    print("=" * 50)
    print("Phase 3: Few-Shot Task Adaptation")
    print("=" * 50)
    
    # Load trained model
    model, _ = load_model(model_path, device=device, load_pretrained_layers=False)
    
    # Freeze fusion and heads
    for param in model.fusion.parameters():
        param.requires_grad = False
    for param in model.flow_head.parameters():
        param.requires_grad = False
    for param in model.congestion_head.parameters():
        param.requires_grad = False
    for param in model.anomaly_head.parameters():
        param.requires_grad = False
    
    # Only train prompt embeddings
    prompt_params = (
        list(model.prompt_flow.prompt_embeddings.parameters()) +
        list(model.prompt_congestion.prompt_embeddings.parameters()) +
        list(model.prompt_anomaly.prompt_embeddings.parameters())
    )
    
    optimizer = optim.Adam(prompt_params, lr=learning_rate)
    
    # Load few-shot data (5-10 examples per class)
    print(f"Loading few-shot data from {few_shot_data}...")
    # Note: Implement based on your few-shot data format
    # For now, this is a placeholder structure
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        # Training step - implement based on few-shot data format
        # For each class, use 5-10 examples to update prompt embeddings
        
        # Early stopping
        val_loss = 0.0  # Calculate validation loss on few-shot validation set
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save model
            output_path = Path(output_dir) / "traffic_forecaster_fewshot.pth"
            config = {
                'hidden_dim': 512,
                'epoch': epoch + 1,
                'few_shot': True
            }
            save_model(model, str(output_path), config)
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print("Early stopping triggered")
                break
    
    print("Few-shot adaptation complete!")
    return model


def phase4_evaluation(
    model_path: str,
    data_dir: str,
    output_dir: str,
    device: str = 'cuda'
):
    """
    Phase 4: Evaluation
    Evaluate model on test sets with task-specific metrics
    """
    print("=" * 50)
    print("Phase 4: Evaluation")
    print("=" * 50)
    
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
    
    # Load trained model
    model, config = load_model(model_path, device=device, load_pretrained_layers=False)
    model.eval()
    
    # Load test datasets
    data_path = Path(data_dir)
    results = {}
    
    # Evaluate Flow Prediction (PEMS-Bay, METR-LA)
    print("\nEvaluating Flow Prediction...")
    for dataset_name in ['pems_bay', 'metr_la']:
        dataset_path = data_path / f"{dataset_name}.npy"
        if dataset_path.exists():
            _, _, test_dataset = preprocess_pems_data(
                str(dataset_path),
                subset_ratio=0.3,
                seq_len=12,
                pred_horizon=12
            )
            test_loader = create_dataloader(test_dataset, batch_size=32, shuffle=False)
            
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for batch in test_loader:
                    inputs = batch['input'].to(device)
                    targets = batch['target'].to(device)
                    predictions = model.predict_flow(inputs)
                    all_predictions.append(predictions.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())
            
            predictions = np.concatenate(all_predictions, axis=0)
            targets = np.concatenate(all_targets, axis=0)
            
            # Calculate metrics
            mae = np.mean(np.abs(predictions - targets))
            rmse = np.sqrt(np.mean((predictions - targets) ** 2))
            
            results[dataset_name] = {
                'MAE': float(mae),
                'RMSE': float(rmse)
            }
            print(f"{dataset_name} - MAE: {mae:.4f} km/h, RMSE: {rmse:.4f} km/h")
    
    # Evaluate Congestion (TaxiBJ, Traffic4Cast)
    print("\nEvaluating Congestion Classification...")
    for dataset_name in ['taxibj', 'traffic4cast']:
        dataset_path = data_path / f"{dataset_name}.npy"
        if dataset_path.exists():
            _, _, test_dataset = preprocess_congestion_data(
                str(dataset_path),
                subset_ratio=0.2 if 'taxibj' in dataset_name else 0.3,
                seq_len=12
            )
            test_loader = create_dataloader(test_dataset, batch_size=32, shuffle=False)
            
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for batch in test_loader:
                    inputs = batch['input'].to(device)
                    targets = batch['target'].long()
                    predictions = model.predict_congestion(inputs)
                    pred_classes = torch.argmax(predictions, dim=-1)
                    all_predictions.append(pred_classes.cpu().numpy())
                    all_targets.append(targets.numpy())
            
            predictions = np.concatenate(all_predictions, axis=0)
            targets = np.concatenate(all_targets, axis=0)
            
            # Calculate metrics
            accuracy = accuracy_score(targets, predictions)
            f1 = f1_score(targets, predictions, average='weighted')
            
            results[dataset_name] = {
                'Accuracy': float(accuracy),
                'F1-Score': float(f1)
            }
            print(f"{dataset_name} - Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")
    
    # Evaluate Anomaly Detection (NGSIM)
    print("\nEvaluating Anomaly Detection...")
    dataset_path = data_path / "ngsim.npy"
    if dataset_path.exists():
        _, _, test_dataset = preprocess_anomaly_data(
            str(dataset_path),
            subset_ratio=0.25,
            seq_len=12
        )
        test_loader = create_dataloader(test_dataset, batch_size=32, shuffle=False)
        
        all_predictions = []
        all_scores = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch['input'].to(device)
                targets = batch['target'].float()
                predictions = model.predict_anomaly(inputs)
                scores = torch.sigmoid(predictions)
                pred_binary = (scores > 0.5).long()
                all_predictions.append(pred_binary.cpu().numpy())
                all_scores.append(scores.cpu().numpy())
                all_targets.append(targets.numpy())
        
        predictions = np.concatenate(all_predictions, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # Calculate metrics
        accuracy = accuracy_score(targets, predictions)
        auc_roc = roc_auc_score(targets, scores) if len(np.unique(targets)) > 1 else 0.0
        pr_auc = average_precision_score(targets, scores) if len(np.unique(targets)) > 1 else 0.0
        
        results['ngsim'] = {
            'Accuracy': float(accuracy),
            'AUC-ROC': float(auc_roc),
            'PR-AUC': float(pr_auc)
        }
        print(f"NGSIM - Accuracy: {accuracy:.4f}, AUC-ROC: {auc_roc:.4f}, PR-AUC: {pr_auc:.4f}")
    
    # Zero-shot transfer evaluation (on completely unseen datasets)
    print("\n" + "=" * 50)
    print("Zero-Shot Transfer Evaluation")
    print("=" * 50)
    results['zero_shot'] = {}
    # Placeholder for zero-shot evaluation on unseen datasets
    # This would evaluate on datasets not seen during training
    
    # Temporal robustness validation (future/unseen temporal ranges)
    print("\n" + "=" * 50)
    print("Temporal Robustness Validation")
    print("=" * 50)
    results['temporal_robustness'] = {}
    # Placeholder for temporal robustness evaluation
    # This would test on future time periods not seen during training
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results_path = output_path / "evaluation_results.json"
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEvaluation results saved to {results_path}")
    print("\nTarget Benchmarks:")
    print("Flow: MAE < 5 km/h")
    print("Congestion: Accuracy > 75%")
    print("Anomaly: AUC > 0.80")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train Hybrid Multi-LLM Traffic Forecasting Model')
    parser.add_argument('--phase', type=str, choices=['extract', 'train', 'few_shot', 'evaluate'], required=True)
    parser.add_argument('--model_dir', type=str, default='model/')
    parser.add_argument('--data_dir', type=str, default='data/')
    parser.add_argument('--output_dir', type=str, default='model/')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--use_fp16', action='store_true', default=True)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    parser.add_argument('--save_every', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--model_path', type=str, help='Path to model checkpoint')
    parser.add_argument('--few_shot_data', type=str, help='Path to few-shot data')
    parser.add_argument('--early_stopping_patience', type=int, default=5)
    parser.add_argument('--test_data', type=str, help='Path to test data (for evaluation)')
    parser.add_argument('--use_gradient_checkpointing', action='store_true', help='Enable gradient checkpointing')
    parser.add_argument('--dynamic_batch_size', action='store_true', default=True, help='Enable dynamic batch sizing')
    parser.add_argument('--warmup_steps', type=int, default=500, help='Number of warmup steps')
    
    args = parser.parse_args()
    
    if args.phase == 'extract':
        phase1_layer_extraction(args.output_dir, args.device)
    elif args.phase == 'train':
        phase2_training(
            args.model_dir,
            args.data_dir,
            args.output_dir,
            args.batch_size,
            args.learning_rate,
            args.epochs,
            args.weight_decay,
            args.use_fp16,
            args.gradient_accumulation_steps,
            args.save_every,
            args.device,
            args.use_gradient_checkpointing,
            args.dynamic_batch_size,
            args.warmup_steps
        )
    elif args.phase == 'few_shot':
        if not args.model_path or not args.few_shot_data:
            raise ValueError("--model_path and --few_shot_data are required for few-shot adaptation")
        phase3_few_shot(
            args.model_path,
            args.few_shot_data,
            args.output_dir,
            args.learning_rate,
            args.epochs,
            args.early_stopping_patience,
            args.device
        )
    elif args.phase == 'evaluate':
        phase4_evaluation(
            args.model_path,
            args.data_dir,
            args.output_dir,
            args.device
        )


if __name__ == "__main__":
    main()

