"""
Federated Training with Modality Alignment - Multiclass Version

This script extends train_federated_cnet_2nd.py with modality alignment losses
that encourage similar feature distributions across clients without sharing raw data.

Multiclass Task: Predict tumor core (necrosis + enhancing) and edema simultaneously

Key Features:
1. Feature Statistics Alignment: Clients align to aggregated global statistics
2. Learnable Prototypes: Shared prototypes represent canonical features
3. Server aggregates both model weights and alignment parameters
"""

import torch
import torch.nn as nn
import argparse
import ast
import gc
from datetime import datetime
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
from tqdm import tqdm
import copy
from time import sleep
import time
import pandas as pd
import numpy as np
import random
import json
from dataset_personalized import ImageDataset
from models import Res18_Classifier, SimpleUNet
from loss import *
from sklearn.metrics import roc_auc_score, confusion_matrix
from federated_modality_alignment_losses import (
    FeatureStatisticsAlignmentLoss,
    PrototypeAlignmentLoss,
    CombinedModalityAlignmentLoss
)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True


def helper_train_with_alignment(unet_model, modality_model, alignment_loss, train_loader, 
                                  unet_optimizer, modality_optimizer, criterion, device, 
                                  alignment_weight=0.1, collect_stats=False):
    """
    Train with modality alignment loss for multiclass classification
    
    Args:
        alignment_weight: Weight for alignment loss (0.1 means 10% of total loss)
        collect_stats: If True, collect feature statistics for server aggregation
    """
    stats_to_aggregate = []
    
    for epoch in range(5):
        unet_model.train()
        modality_model.train()
        train_bar = train_loader
        total_loss, total_num = 0.0, 0
        total_task_loss, total_align_loss = 0.0, 0.0
        
        for case_batch, label_batch in train_bar:
            case_batch = case_batch.to(device)
            label_batch = label_batch.to(device)
            
            # Zero gradients
            unet_optimizer.zero_grad()
            modality_optimizer.zero_grad()
            
            # Forward through modality model
            modality_features = modality_model(case_batch)
            
            # Task loss (multiclass classification)
            logits_collect, _ = unet_model(modality_features)
            task_loss = 0
            ic_weight = [0.25, 0.5, 0.75, 1.0]
            
            for idx, logits in enumerate(logits_collect):
                loss_val = criterion(logits, label_batch.float())
                task_loss += ic_weight[idx] * loss_val
            
            # Alignment loss (encourages similar features across clients)
            if isinstance(alignment_loss, CombinedModalityAlignmentLoss):
                align_loss, _ = alignment_loss(modality_features)
            else:
                align_loss = alignment_loss(modality_features)
            
            # Combined loss
            loss = task_loss + alignment_weight * align_loss
            loss.backward()
            
            # Update both models
            unet_optimizer.step()
            modality_optimizer.step()
            
            total_num += case_batch.size(0)
            total_loss += loss.item() * case_batch.size(0)
            total_task_loss += task_loss.item() * case_batch.size(0)
            total_align_loss += align_loss.item() * case_batch.size(0)
            
            # Collect statistics for aggregation
            if collect_stats and isinstance(alignment_loss, (FeatureStatisticsAlignmentLoss, CombinedModalityAlignmentLoss)):
                with torch.no_grad():
                    if isinstance(alignment_loss, CombinedModalityAlignmentLoss):
                        local_stats = alignment_loss.get_local_statistics(modality_features)
                    else:
                        local_stats = alignment_loss.compute_local_statistics(modality_features)
                    if local_stats is not None:
                        stats_to_aggregate.append(local_stats)
    
    avg_stats = None
    if stats_to_aggregate:
        # Average statistics over all batches
        avg_stats = {
            'mean': torch.stack([s['mean'] for s in stats_to_aggregate]).mean(dim=0),
            'std': torch.stack([s['std'] for s in stats_to_aggregate]).mean(dim=0)
        }
    
    return {
        'total_loss': total_loss / total_num,
        'task_loss': total_task_loss / total_num,
        'alignment_loss': total_align_loss / total_num,
        'statistics': avg_stats
    }


def evaluate(labels, pred):
    """Evaluate multiclass predictions"""
    out_results = [p > 0.5 for p in pred]
    
    if labels.shape[1] > 1:
        # Multi-class classification case
        auc_score = roc_auc_score(labels, pred, average='macro', multi_class='ovr')
    else:
        # Binary classification case
        auc_score = roc_auc_score(labels, pred, average='macro')

    cm = multilabel_confusion_matrix(labels, out_results)
    tn, fp, fn, tp = cm['tn'], cm['fp'], cm['fn'], cm['tp']
    acc = (tp + tn) / (tn + fp + fn + tp + 1e-7)
    return acc


def multilabel_confusion_matrix(y_true, y_pred):
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    n_classes = y_true.shape[1]
    results = {'tn': [], 'fp': [], 'fn': [], 'tp': []}

    for i in range(n_classes):
        tn, fp, fn, tp = confusion_matrix(y_true[:, i], y_pred[:, i], labels=[0, 1]).ravel()
        results['tn'].append(tn)
        results['fp'].append(fp)
        results['fn'].append(fn)
        results['tp'].append(tp)

    results['tn'] = np.sum(results['tn'])
    results['fp'] = np.sum(results['fp'])
    results['fn'] = np.sum(results['fn'])
    results['tp'] = np.sum(results['tp'])

    return results


def helper_validate(unet_model, modality_model, val_loader, device, criterion):
    """Validate multiclass model"""
    unet_model.eval()
    modality_model.eval()
    val_bar = val_loader
    total_loss, total_num = 0.0, 0
    val_labels, pred_results = [], []

    with torch.no_grad():
        for case_batch, label_batch in val_bar:
            case_batch = case_batch.to(device)
            label_batch = label_batch.to(device)
            
            modality_features = modality_model(case_batch)
            logits_collect, _ = unet_model(modality_features)
            
            loss = 0
            ic_weight = [0.25, 0.5, 0.75, 1.0]
            for idx, logits in enumerate(logits_collect):
                loss += ic_weight[idx] * criterion(logits, label_batch.float())
            
            pred = torch.sigmoid(logits_collect[-1])
            
            total_num += case_batch.size(0)
            total_loss += loss.item() * case_batch.size(0)
            pred_results.append(pred.cpu())
            val_labels.append(label_batch.cpu())

    pred_results = torch.cat(pred_results, dim=0).numpy()
    val_labels = torch.cat(val_labels, dim=0).numpy()
    
    # Compute accuracy
    acc = evaluate(val_labels, pred_results)
    
    return acc


def aggregate_statistics(client_stats, weights):
    """
    Aggregate feature statistics from multiple clients
    
    Args:
        client_stats: List of dicts with 'mean' and 'std' tensors
        weights: Client weights for aggregation
    Returns:
        Aggregated statistics dict
    """
    if not client_stats or all(s is None for s in client_stats):
        return None
    
    # Filter out None values
    valid_stats = [(s, w) for s, w in zip(client_stats, weights) if s is not None]
    if not valid_stats:
        return None
    
    stats, stats_weights = zip(*valid_stats)
    stats_weights = torch.tensor(stats_weights)
    stats_weights = stats_weights / stats_weights.sum()  # Normalize
    
    global_mean = sum(w * s['mean'] for w, s in zip(stats_weights, stats))
    global_std = sum(w * s['std'] for w, s in zip(stats_weights, stats))
    
    return {'mean': global_mean, 'std': global_std}


def aggregate_models(client_models, weights, device="cpu"):
    """Aggregate model parameters using FedAvg"""
    global_model = copy.deepcopy(client_models[0])
    global_model.to(device)
    global_model.train()

    for global_param in global_model.parameters():
        global_param.data = torch.zeros_like(global_param.data)

    for client_model, weight in zip(client_models, weights):
        for global_param, client_param in zip(global_model.parameters(), client_model.parameters()):
            global_param.data += weight * client_param.data

    return global_model


def aggregate_alignment_modules(client_alignments, weights, device="cpu"):
    """
    Aggregate alignment loss modules (e.g., prototypes)
    """
    if not client_alignments:
        return None
    
    # Aggregate prototype parameters if they exist
    global_alignment = copy.deepcopy(client_alignments[0])
    global_alignment.to(device)
    
    # Check if module has prototypes
    if hasattr(global_alignment, 'prototypes') or (hasattr(global_alignment, 'proto_loss') and hasattr(global_alignment.proto_loss, 'prototypes')):
        # Get the actual prototype module
        if hasattr(global_alignment, 'prototypes'):
            proto_param = global_alignment.prototypes
        else:
            proto_param = global_alignment.proto_loss.prototypes
        
        # Zero out
        proto_param.data = torch.zeros_like(proto_param.data)
        
        # Aggregate
        for client_align, weight in zip(client_alignments, weights):
            if hasattr(client_align, 'prototypes'):
                client_proto = client_align.prototypes
            else:
                client_proto = client_align.proto_loss.prototypes
            proto_param.data += weight * client_proto.data
    
    return global_alignment


def train(method="FedAvg", csv_path=None, client_list=None, num_rounds=200, device=0, 
          img_size=None, checkpoint=None, batch_size=8, num_workers=4, patience=20, 
          starting_lr=1e-3, save_dir=None, alignment_type='statistics', alignment_weight=0.1):
    """
    Federated training with modality alignment for multiclass task
    
    Args:
        alignment_type: Type of alignment ('statistics', 'prototypes', 'combined')
        alignment_weight: Weight for alignment loss
    """
    
    temp_path = ""
    for client in client_list:
        temp_path = str(client) + "_" + temp_path
    model_save_path = save_dir + temp_path + "/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)
    
    # Save configuration
    config_dict = {
        'task': 'multiclass',
        'alignment_type': alignment_type,
        'alignment_weight': alignment_weight,
        'clients': client_list,
        'num_rounds': num_rounds,
        'batch_size': batch_size,
        'learning_rate': starting_lr
    }
    with open(model_save_path + "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    df = pd.read_csv(csv_path)
    criterion = MultiLabelFocalLoss().to(device)
    
    # Multiclass configuration
    config = {
        'dataset': 'brats',
        'task': 'multiclass',
        'combine': {
            'core': ['necrosis', 'enhancing'],
            'edema': ['edema']
        },
        'clients': {
            "4": ["flair"],
            "6": ["flair", "t1ce"],
            "13": ["t1ce", "t2"],
            "20": ["flair", "t2"],
        }
    }
    
    # Global UNet for multiclass (2 classes: core, edema)
    num_classes = len(config['combine'])
    global_unet = Res18_Classifier(num_classes=num_classes).to(device)
    
    # Local modality models (NOT aggregated, but use alignment)
    local_modality_models = {}
    local_alignment_losses = {}
    
    for client in client_list:
        local_modality_models[client] = SimpleUNet(in_channels=3).to(device)
        
        # Create alignment loss module for each client
        if alignment_type == 'statistics':
            local_alignment_losses[client] = FeatureStatisticsAlignmentLoss(num_channels=3).to(device)
        elif alignment_type == 'prototypes':
            local_alignment_losses[client] = PrototypeAlignmentLoss(num_prototypes=16, feature_dim=3).to(device)
        elif alignment_type == 'combined':
            local_alignment_losses[client] = CombinedModalityAlignmentLoss(
                use_statistics=True,
                use_prototypes=True,
                use_normalization=True
            ).to(device)
    
    # Setup dataloaders
    train_dataloaders = {}
    val_dataloaders = {}
    num_train_samples_clients = []
    
    for client in client_list:
        train_df = df[(df['client_id'] == client) & (df['split'] == "train")].reset_index(drop=True)
        num_train_samples_clients.append(len(train_df))
        train_dataset = ImageDataset(train_df, img_size, config, mode='train', client_id=client)
        train_dataloaders[client] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        
        val_df = df[(df['client_id'] == client) & (df['split'] == "val")].reset_index(drop=True)
        val_dataset = ImageDataset(val_df, img_size, config, mode='val', client_id=client)
        val_dataloaders[client] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    best_acc = 0.0
    rounds_since_improvement = 0
    start_round = 0
    
    # Track best accuracy for each client (for personalized models)
    best_local_acc = {client: 0.0 for client in client_list}
    
    # Load checkpoint if specified
    if checkpoint is not None:
        start_round = checkpoint + 1
        checkpoint_path = model_save_path + f"_unet_round_{checkpoint}_client_global.pth"
        if os.path.exists(checkpoint_path):
            checkpoint_dict = torch.load(checkpoint_path)
            global_unet.load_state_dict(checkpoint_dict['model_state_dict'])
            best_acc = checkpoint_dict.get('val_acc', 0.0)
            print(f"Loaded global UNet checkpoint from round {checkpoint}, Val Acc: {best_acc:.4f}")
            
            # Load local modality models and alignment losses
            for client in client_list:
                modality_checkpoint_path = model_save_path + f"_modality_round_{checkpoint}_client_{client}.pth"
                if os.path.exists(modality_checkpoint_path):
                    modality_checkpoint = torch.load(modality_checkpoint_path)
                    local_modality_models[client].load_state_dict(modality_checkpoint['model_state_dict'])
                    print(f"Loaded modality model for client {client} from round {checkpoint}")
                    
                    # Load alignment loss state if exists
                    if 'alignment_state_dict' in modality_checkpoint:
                        local_alignment_losses[client].load_state_dict(modality_checkpoint['alignment_state_dict'])
                        print(f"Loaded alignment loss for client {client}")
                else:
                    print(f"Warning: No modality checkpoint found for client {client} at round {checkpoint}")
        else:
            print(f"Warning: Checkpoint {checkpoint_path} not found, starting from scratch")
    
    # Training loop
    weights = np.array(num_train_samples_clients) / np.sum(num_train_samples_clients)
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    
    for round in range(start_round, num_rounds):
        if round % 5 == 0:
            torch.cuda.empty_cache()
        
        print(f"\n{'='*60}\nRound {round+1}/{num_rounds}\n{'='*60}")
        
        # Client training
        client_unets = [copy.deepcopy(global_unet) for _ in range(len(client_list))]
        train_results = []
        client_statistics = []
        
        for i, client_id in enumerate(client_list):
            print(f"\nTraining Client {client_id}...")
            
            client_unet = client_unets[i].to(device)
            client_modality_model = local_modality_models[client_id].to(device)
            client_alignment = local_alignment_losses[client_id].to(device)
            
            # Optimizers
            unet_optimizer = optim.Adam(client_unet.parameters(), lr=starting_lr, weight_decay=1e-5)
            modality_optimizer = optim.Adam(client_modality_model.parameters(), lr=starting_lr, weight_decay=1e-5)
            
            # Train
            result = helper_train_with_alignment(
                client_unet,
                client_modality_model,
                client_alignment,
                train_dataloaders[client_id],
                unet_optimizer,
                modality_optimizer,
                criterion,
                device,
                alignment_weight=alignment_weight,
                collect_stats=True
            )
            
            train_results.append(result)
            client_statistics.append(result['statistics'])
            
            print(f"Client {client_id} - Task Loss: {result['task_loss']:.4f}, "
                  f"Align Loss: {result['alignment_loss']:.4f}")
            
            # Validate
            val_acc = helper_validate(client_unet, client_modality_model, val_dataloaders[client_id], device, criterion)
            print(f"Client {client_id} - Val Acc: {val_acc:.4f}")
            
            # Save personalized models if this is the best for this client
            if val_acc > best_local_acc[client_id]:
                best_local_acc[client_id] = val_acc
                print(f"New best personalized model for client {client_id}! Acc: {val_acc:.4f}")
                
                # Save personalized UNet
                torch.save({
                    'round': round,
                    'model_state_dict': client_unet.state_dict(),
                    'val_acc': val_acc
                }, model_save_path + f"_personalized_unet_client_{client_id}.pth")
                
                # Save personalized modality model
                torch.save({
                    'round': round,
                    'model_state_dict': client_modality_model.state_dict(),
                    'val_acc': val_acc
                }, model_save_path + f"_personalized_modality_client_{client_id}.pth")
                
                # Save alignment loss state
                torch.save({
                    'round': round,
                    'alignment_state_dict': client_alignment.state_dict(),
                    'val_acc': val_acc
                }, model_save_path + f"_personalized_alignment_client_{client_id}.pth")
        
        # Server aggregation
        print("\nAggregating models...")
        
        # Aggregate UNet
        global_unet = aggregate_models(client_unets, weights_tensor, device)
        
        # Aggregate statistics (for statistics-based alignment)
        if alignment_type in ['statistics', 'combined']:
            global_stats = aggregate_statistics(client_statistics, weights)
            if global_stats is not None:
                print(f"Global stats - Mean: {global_stats['mean'].mean():.4f}, Std: {global_stats['std'].mean():.4f}")
                
                # Update all clients with global statistics
                for client_id in client_list:
                    if isinstance(local_alignment_losses[client_id], CombinedModalityAlignmentLoss):
                        local_alignment_losses[client_id].update_from_server(global_stats=global_stats)
                    else:
                        local_alignment_losses[client_id].update_global_statistics(global_stats)
        
        # Aggregate prototypes (for prototype-based alignment)
        if alignment_type in ['prototypes', 'combined']:
            alignment_list = [local_alignment_losses[c] for c in client_list]
            global_alignment = aggregate_alignment_modules(alignment_list, weights_tensor, device)
            
            # Distribute aggregated prototypes back to clients
            for client_id in client_list:
                if isinstance(local_alignment_losses[client_id], CombinedModalityAlignmentLoss):
                    if hasattr(global_alignment.proto_loss, 'prototypes'):
                        local_alignment_losses[client_id].update_from_server(
                            global_prototypes=global_alignment.proto_loss.prototypes.data
                        )
                elif hasattr(global_alignment, 'prototypes'):
                    local_alignment_losses[client_id].prototypes.data = global_alignment.prototypes.data
        
        # Global validation
        global_unet.eval()
        val_acc_total = 0.0
        for client_id in client_list:
            val_acc = helper_validate(
                global_unet,
                local_modality_models[client_id],
                val_dataloaders[client_id],
                device,
                criterion
            )
            val_acc_total += val_acc
        
        val_acc_avg = val_acc_total / len(client_list)
        print(f"\nGlobal Val Acc: {val_acc_avg:.4f}")
        
        if val_acc_avg > best_acc:
            best_acc = val_acc_avg
            print(f"New best model! Acc: {best_acc:.4f}")
            rounds_since_improvement = 0
            
            # Save best model
            torch.save({
                'round': round,
                'global_unet': global_unet.state_dict(),
                'val_acc': best_acc
            }, model_save_path + "_best_global.pth")
            
            for client_id in client_list:
                torch.save({
                    'modality_model': local_modality_models[client_id].state_dict(),
                    'alignment_loss': local_alignment_losses[client_id].state_dict()
                }, model_save_path + f"_best_client_{client_id}.pth")
        else:
            rounds_since_improvement += 1
        
        # Save checkpoint every 5 rounds
        if round % 5 == 0:
            # Save global UNet checkpoint
            torch.save({
                'round': round,
                'model_state_dict': global_unet.state_dict(),
                'val_acc': val_acc_avg
            }, model_save_path + f"_unet_round_{round}_client_global.pth")
            print(f"Saved global UNet checkpoint at round {round}")
            
            # Save local modality models and alignment losses for each client
            for client_id in client_list:
                modality_save_path = model_save_path + f"_modality_round_{round}_client_{client_id}.pth"
                torch.save({
                    'round': round,
                    'model_state_dict': local_modality_models[client_id].state_dict(),
                    'alignment_state_dict': local_alignment_losses[client_id].state_dict(),
                    'val_acc': val_acc_avg
                }, modality_save_path)
                print(f"Saved modality model and alignment loss for client {client_id} at round {round}")
            
            # Remove old checkpoints from 10 rounds ago to save space
            if round >= 10:
                old_round = round - 10
                old_unet_path = model_save_path + f"_unet_round_{old_round}_client_global.pth"
                if os.path.exists(old_unet_path):
                    os.remove(old_unet_path)
                    print(f"Removed old UNet checkpoint from round {old_round}")
                
                for client_id in client_list:
                    old_modality_path = model_save_path + f"_modality_round_{old_round}_client_{client_id}.pth"
                    if os.path.exists(old_modality_path):
                        os.remove(old_modality_path)
                        print(f"Removed old modality checkpoint for client {client_id} from round {old_round}")
        
        if rounds_since_improvement >= patience:
            print(f"Early stopping at round {round+1}")
            break
    
    return global_unet


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default="FedAvg")
    parser.add_argument('--csv_path', type=str, default="/home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv")
    parser.add_argument('--clients', type=str, default="[4,6,13,20]")
    parser.add_argument('--num_rounds', type=int, default=100)
    parser.add_argument('--img_size', type=str, default="[224]")
    parser.add_argument('--checkpoint', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--starting_lr', type=float, default=1e-3)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default="/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/modality_alignment_multiclass/")
    parser.add_argument('--alignment_type', type=str, default='combined', choices=['statistics', 'prototypes', 'combined'])
    parser.add_argument('--alignment_weight', type=float, default=0.1, help='Weight for alignment loss')
    
    args = parser.parse_args()
    
    client_list = ast.literal_eval(args.clients)
    img_size = ast.literal_eval(args.img_size)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    
    print(f"Using device: {device}")
    print(f"Task: Multiclass (2 classes: core, edema)")
    print(f"Alignment type: {args.alignment_type}")
    print(f"Alignment weight: {args.alignment_weight}")
    print(f"Save directory: {args.save_dir}")
    
    train(
        method=args.method,
        csv_path=args.csv_path,
        client_list=client_list,
        num_rounds=args.num_rounds,
        device=device,
        img_size=img_size,
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        patience=args.patience,
        starting_lr=args.starting_lr,
        save_dir=args.save_dir,
        alignment_type=args.alignment_type,
        alignment_weight=args.alignment_weight
    )
