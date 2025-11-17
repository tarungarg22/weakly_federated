"""
Federated Multiclass Training with Statistical Prototype Alignment

Extends train_federated_multiclass_with_modality_alignment.py with additional
statistical prototype-based alignment losses.
"""

import torch
import torch.nn as nn
import argparse
import ast
from datetime import datetime
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import copy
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
    CombinedModalityAlignmentLoss,
    HigherOrderStatisticsAlignmentLoss,
    HistogramPrototypeAlignmentLoss,
    SpectralPrototypeAlignmentLoss
)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True


def helper_train_with_alignment(unet_model, modality_model, alignment_loss, train_loader, 
                                  unet_optimizer, modality_optimizer, criterion, device, 
                                  alignment_weight=0.1, collect_stats=False):
    """Train with modality alignment loss for multiclass"""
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
            
            unet_optimizer.zero_grad()
            modality_optimizer.zero_grad()
            
            # Forward through modality model
            modality_features = modality_model(case_batch)
            
            # Task loss (classification)
            logits_collect, _ = unet_model(modality_features)
            task_loss = 0
            ic_weight = [0.25, 0.5, 0.75, 1.0]
            
            for idx, logits in enumerate(logits_collect):
                loss_val = criterion(logits, label_batch.float())
                task_loss += ic_weight[idx] * loss_val
            
            # Alignment loss
            if isinstance(alignment_loss, CombinedModalityAlignmentLoss):
                align_loss, _ = alignment_loss(modality_features)
            else:
                align_loss = alignment_loss(modality_features)
            
            # Combined loss
            loss = task_loss + alignment_weight * align_loss
            loss.backward()
            
            unet_optimizer.step()
            modality_optimizer.step()
            
            total_num += case_batch.size(0)
            total_loss += loss.item() * case_batch.size(0)
            total_task_loss += task_loss.item() * case_batch.size(0)
            total_align_loss += align_loss.item() * case_batch.size(0)
            
            # Collect statistics for aggregation
            if collect_stats:
                with torch.no_grad():
                    if hasattr(alignment_loss, 'compute_local_statistics'):
                        local_stats = alignment_loss.compute_local_statistics(modality_features)
                        if local_stats is not None:
                            stats_to_aggregate.append(local_stats)
    
    avg_stats = None
    if stats_to_aggregate:
        avg_stats = {}
        stat_keys = stats_to_aggregate[0].keys()
        for key in stat_keys:
            values = [s[key] for s in stats_to_aggregate if key in s]
            if values:
                avg_stats[key] = torch.stack(values).mean(dim=0)
    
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
        auc_score = roc_auc_score(labels, pred, average='macro', multi_class='ovr')
    else:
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
    val_acc = evaluate(val_labels, pred_results)
    return val_acc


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


def aggregate_statistics(client_stats_list, weights):
    """Aggregate statistics from all clients"""
    if not client_stats_list or all(s is None for s in client_stats_list):
        return None
    
    valid_stats = [(s, w) for s, w in zip(client_stats_list, weights) if s is not None]
    if not valid_stats:
        return None
    
    aggregated = {}
    stat_keys = valid_stats[0][0].keys()
    
    for key in stat_keys:
        values_and_weights = [(s[key], w) for s, w in valid_stats if key in s]
        if values_and_weights:
            weighted_sum = sum(v * w for v, w in values_and_weights)
            total_weight = sum(w for _, w in values_and_weights)
            aggregated[key] = weighted_sum / total_weight
    
    return aggregated


def federated_train_multiclass_statistical_prototypes(client_list, num_rounds, batch_size, img_size, num_workers, 
                                                        csv_path, starting_lr, save_dir, device, checkpoint=None,
                                                        alignment_type='higher_order', alignment_weight=0.1, num_classes=3):
    """
    Federated multiclass training with statistical prototype alignment
    """
    
    temp_path = ""
    for client in client_list:
        temp_path = str(client) + "_" + temp_path
    model_save_path = save_dir + temp_path + "/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)
    
    config_dict = {
        'alignment_type': alignment_type,
        'alignment_weight': alignment_weight,
        'clients': client_list,
        'num_rounds': num_rounds,
        'num_classes': num_classes
    }
    with open(model_save_path + "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    df = pd.read_csv(csv_path)
    criterion = MultiLabelFocalLoss().to(device)
    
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
    
    # Global UNet
    global_unet = Res18_Classifier(num_classes=num_classes).to(device)
    
    # Local modality models and alignment losses
    local_modality_models = {}
    local_alignment_losses = {}
    
    for client in client_list:
        local_modality_models[client] = SimpleUNet(in_channels=3).to(device)
        
        # Create alignment loss based on type
        if alignment_type == 'statistics':
            local_alignment_losses[client] = FeatureStatisticsAlignmentLoss(num_channels=3).to(device)
        elif alignment_type == 'higher_order':
            local_alignment_losses[client] = HigherOrderStatisticsAlignmentLoss(
                num_channels=3,
                use_skewness=True,
                use_kurtosis=True,
                use_percentiles=True,
                use_energy=True,
                use_correlation=True
            ).to(device)
        elif alignment_type == 'histogram':
            local_alignment_losses[client] = HistogramPrototypeAlignmentLoss(
                num_channels=3,
                num_bins=32
            ).to(device)
        elif alignment_type == 'spectral':
            local_alignment_losses[client] = SpectralPrototypeAlignmentLoss(
                num_channels=3,
                num_freq_bands=8
            ).to(device)
        elif alignment_type == 'all_stats':
            # Combined statistical prototypes
            class CombinedStatisticalPrototypes(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.basic_stats = FeatureStatisticsAlignmentLoss(num_channels=3)
                    self.higher_order = HigherOrderStatisticsAlignmentLoss(
                        num_channels=3,
                        use_skewness=True,
                        use_kurtosis=True,
                        use_percentiles=True,
                        use_energy=True,
                        use_correlation=True
                    )
                    self.histogram = HistogramPrototypeAlignmentLoss(num_channels=3, num_bins=32)
                    self.spectral = SpectralPrototypeAlignmentLoss(num_channels=3, num_freq_bands=8)
                
                def forward(self, features):
                    loss1 = self.basic_stats(features)
                    loss2 = 0.5 * self.higher_order(features)
                    loss3 = 0.3 * self.histogram(features)
                    loss4 = 0.2 * self.spectral(features)
                    return loss1 + loss2 + loss3 + loss4
                
                def compute_local_statistics(self, features):
                    stats = {}
                    stats.update(self.basic_stats.compute_local_statistics(features))
                    stats.update(self.higher_order.compute_local_statistics(features))
                    stats.update(self.histogram.compute_local_statistics(features))
                    stats.update(self.spectral.compute_local_statistics(features))
                    return stats
                
                def update_global_statistics(self, global_stats):
                    self.basic_stats.update_global_statistics(global_stats)
                    self.higher_order.update_global_statistics(global_stats)
                    self.histogram.update_global_statistics(global_stats)
                    self.spectral.update_global_statistics(global_stats)
            
            local_alignment_losses[client] = CombinedStatisticalPrototypes().to(device)
    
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
    start_round = 0
    best_local_acc = {client: 0.0 for client in client_list}
    
    # Load checkpoint if specified
    if checkpoint is not None:
        start_round = checkpoint + 1
        checkpoint_path = model_save_path + f"_unet_round_{checkpoint}_client_global.pth"
        if os.path.exists(checkpoint_path):
            checkpoint_dict = torch.load(checkpoint_path)
            global_unet.load_state_dict(checkpoint_dict['model_state_dict'])
            best_acc = checkpoint_dict.get('val_acc', 0.0)
            print(f"Loaded checkpoint from round {checkpoint}")
    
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
            
            unet_optimizer = optim.Adam(client_unet.parameters(), lr=starting_lr, weight_decay=1e-5)
            modality_optimizer = optim.Adam(client_modality_model.parameters(), lr=starting_lr, weight_decay=1e-5)
            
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
            
            print(f"Client {client_id} - Task Loss: {result['task_loss']:.4f}, Align Loss: {result['alignment_loss']:.4f}")
            
            # Validate
            val_acc = helper_validate(client_unet, client_modality_model, val_dataloaders[client_id], device, criterion)
            print(f"Client {client_id} - Val Acc: {val_acc:.4f}")
            
            if val_acc > best_local_acc[client_id]:
                best_local_acc[client_id] = val_acc
                torch.save({
                    'round': round,
                    'model_state_dict': client_unet.state_dict(),
                    'val_acc': val_acc
                }, model_save_path + f"_personalized_unet_client_{client_id}.pth")
                
                torch.save({
                    'round': round,
                    'model_state_dict': client_modality_model.state_dict(),
                    'alignment_state_dict': client_alignment.state_dict(),
                    'val_acc': val_acc
                }, model_save_path + f"_personalized_modality_client_{client_id}.pth")
        
        # Server aggregation
        print("\nAggregating models...")
        global_unet = aggregate_models(client_unets, weights_tensor, device)
        
        # Aggregate statistics
        global_stats = aggregate_statistics(client_statistics, weights)
        if global_stats is not None:
            print(f"Aggregated {len(global_stats)} statistical prototypes")
            for client_id in client_list:
                local_alignment_losses[client_id].update_global_statistics(global_stats)
        
        # Save checkpoint
        if (round + 1) % 5 == 0:
            torch.save({
                'round': round,
                'model_state_dict': global_unet.state_dict(),
                'val_acc': best_acc
            }, model_save_path + f"_unet_round_{round}_client_global.pth")
            
            for client_id in client_list:
                torch.save({
                    'round': round,
                    'model_state_dict': local_modality_models[client_id].state_dict(),
                    'alignment_state_dict': local_alignment_losses[client_id].state_dict()
                }, model_save_path + f"_modality_round_{round}_client_{client_id}.pth")
            # remove previous checkpoint to save space
            if round >= 5:
                prev_round = round - 5
                prev_unet_path = model_save_path + f"_unet_round_{prev_round}_client_global.pth"
                if os.path.exists(prev_unet_path):
                    os.remove(prev_unet_path)
                for client_id in client_list:
                    prev_modality_path = model_save_path + f"_modality_round_{prev_round}_client_{client_id}.pth"
                    if os.path.exists(prev_modality_path):
                        os.remove(prev_modality_path)
    print("\nTraining completed!")
    for client_id in client_list:
        print(f"Client {client_id} best acc: {best_local_acc[client_id]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--clients', type=str, default="4,6,13,20")
    parser.add_argument('--num_rounds', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--save_dir', type=str, default='./checkpoints/multiclass_statistical_prototypes/')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--checkpoint', type=int, default=None)
    parser.add_argument('--alignment_type', type=str, default='higher_order',
                       choices=['statistics', 'higher_order', 'histogram', 'spectral', 'all_stats'])
    parser.add_argument('--alignment_weight', type=float, default=0.1)
    parser.add_argument('--num_classes', type=int, default=3)
    
    args = parser.parse_args()
    client_list = [int(c) for c in args.clients.split(',')]
    
    federated_train_multiclass_statistical_prototypes(
        client_list=client_list,
        num_rounds=args.num_rounds,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        csv_path=args.csv_path,
        starting_lr=args.learning_rate,
        save_dir=args.save_dir,
        device=args.device,
        checkpoint=args.checkpoint,
        alignment_type=args.alignment_type,
        alignment_weight=args.alignment_weight,
        num_classes=args.num_classes
    )
