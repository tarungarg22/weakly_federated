"""
Federated Aggregation Network Training with Statistical Prototype Alignment

Extends train_federated_agg_net_with_modality_alignment.py with additional
statistical prototype-based alignment losses.

Key Features:
1. Trains aggregation network (Res_Scoring) + local modality models (SimpleUNet)
2. Uses client-specific pretrained models (frozen) for supervision
3. Adds statistical prototype alignment to encourage similar features across clients
4. Server aggregates both aggregation network and statistical prototypes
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
from models import *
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


class AggNetWithStatisticalPrototypes(object):
    """Aggregation network training with statistical prototype alignment"""

    def __init__(self, args, model, modality_model, alignment_loss, train_loader, val_loader, 
                 client_id, pretrained_models, alignment_weight=0.1):
        """
        Args:
            alignment_loss: Statistical prototype alignment loss module
            alignment_weight: Weight for alignment loss term
        """
        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.num_classes = args.num_classes
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.client_id = client_id
        self.task = args.task
        self.lr = args.learning_rate
        self.model = model
        self.modality_model = modality_model
        self.alignment_loss = alignment_loss
        self.alignment_weight = alignment_weight
        self.device = args.device
        self.loss_weight = args.loss_weight if args.loss_weight is not None else [1.0, 1.0, 1.0, 1.0, 5.0]

        # Use pre-loaded pretrained models
        if self.task == "binary":
            self.binary_model = pretrained_models['binary_model']
            self.binary_modality_model = pretrained_models['binary_modality_model']
        else:
            self.binary_model = pretrained_models['binary_model']
            self.binary_modality_model = pretrained_models['binary_modality_model']
            self.multi_model = pretrained_models['multi_model']
            self.multi_modality_model = pretrained_models['multi_modality_model']
            self.bin_score_model = pretrained_models['bin_score_model']
            self.bin_score_modality_model = pretrained_models['bin_score_modality_model']

        self.score_optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.modality_optimizer = optim.Adam(self.modality_model.parameters(), lr=self.lr, weight_decay=1e-5)
    
        self.loss = nn.BCEWithLogitsLoss().to(self.device)
        self.sminloss_intra = SimMinLoss().to(self.device)
        self.sminloss_inter = SimMinLoss(intra=False).to(self.device)
        self.smaxloss = SimMaxLoss_intraclass().to(self.device)
        self.aggrementloss = AggrementLoss().to(self.device)

    def train(self, epoch, collect_stats=False):
        """Train with statistical prototype alignment"""
        self.model.train()
        self.modality_model.train()

        train_bar = self.train_loader
        total_loss, total_num = 0.0, 0
        total_agg_loss, total_align_loss = 0.0, 0.0
        clloss_epoch = {}
        stats_to_aggregate = []

        for epoch in range(1, self.epochs + 1):
            for idx, (case_batch, label_batch) in enumerate(train_bar):
                case_batch = case_batch.to(self.device)
                label_batch = label_batch.to(self.device)
                
                # Get predictions from pretrained models
                pred_binary, pred_multi, map_collect_binary, map_collect_multi = self.step(case_batch, label_batch)
            
                # Zero gradients
                self.score_optimizer.zero_grad()
                self.modality_optimizer.zero_grad()
                
                # Forward through local modality model
                modality_features = self.modality_model(case_batch)
                
                # Aggregation network loss
                agg_loss, clloss_collect = self.score_step(case_batch, modality_features, label_batch, 
                                                            map_collect_binary, map_collect_multi)
                
                # Statistical prototype alignment loss
                if isinstance(self.alignment_loss, CombinedModalityAlignmentLoss):
                    align_loss, _ = self.alignment_loss(modality_features)
                else:
                    align_loss = self.alignment_loss(modality_features)
                
                # Combined loss
                total_loss_batch = agg_loss + self.alignment_weight * align_loss
                total_loss_batch.backward()
                
                # Update both models
                self.score_optimizer.step()
                self.modality_optimizer.step()

                total_num += case_batch.size(0)
                total_loss += total_loss_batch.item() * case_batch.size(0)
                total_agg_loss += agg_loss.item() * case_batch.size(0)
                total_align_loss += align_loss.item() * case_batch.size(0)
                
                for k, v in {**clloss_collect}.items():
                    clloss_epoch[k] = (clloss_epoch.get(k, 0)) + v.item() * case_batch.size(0)
                
                # Collect statistics for aggregation
                if collect_stats:
                    with torch.no_grad():
                        if hasattr(self.alignment_loss, 'compute_local_statistics'):
                            local_stats = self.alignment_loss.compute_local_statistics(modality_features)
                            if local_stats is not None:
                                stats_to_aggregate.append(local_stats)
            
            for k in clloss_epoch.keys():
                clloss_epoch[k] = clloss_epoch[k] / total_num

        avg_stats = None
        if stats_to_aggregate:
            # Average statistics over all batches
            avg_stats = {}
            stat_keys = stats_to_aggregate[0].keys()
            for key in stat_keys:
                values = [s[key] for s in stats_to_aggregate if key in s]
                if values:
                    avg_stats[key] = torch.stack(values).mean(dim=0)

        return {
            'total_loss': total_loss / total_num,
            'agg_loss': total_agg_loss / total_num,
            'alignment_loss': total_align_loss / total_num,
            'statistics': avg_stats
        }

    def step(self, case_batch, label_batch):
        """Pass through client-specific pretrained models (frozen)"""
        with torch.no_grad():
            binary_features = self.binary_modality_model(case_batch)
            logits_collect_binary, map_collect_binary = self.binary_model(binary_features)
        pred_binary = torch.sigmoid(logits_collect_binary[-1])

        if self.task == "binary":
            return pred_binary.cpu(), None, map_collect_binary, None
        else:
            with torch.no_grad():
                multi_features = self.multi_modality_model(case_batch)
                logits_collect_multi, map_collect_multi = self.multi_model(multi_features)
            pred_multi = torch.sigmoid(logits_collect_multi[-1])
            return pred_binary.cpu(), pred_multi.cpu(), map_collect_binary, map_collect_multi

    def normalize_map(self, tensor):
        a1, a2, a3, a4 = tensor.size()
        tensor = tensor.view(a1, a2, -1)
        tensor_min = tensor.min(2, keepdim=True)[0]
        tensor_max = tensor.max(2, keepdim=True)[0]
        tensor = (tensor - tensor_min) / (tensor_max - tensor_min + 1e-5)
        tensor = tensor.view(a1, a2, a3, a4)
        return tensor
    
    def score_step(self, case_batch, modality_features, label_batch, map_collect_binary, map_collect_multi):
        """Train aggregation network"""
        loss = 0
        loss_collect = {}

        if self.task == "binary":
            _, foreground, background, binary_ame_map = self.model(modality_features, map_collect_binary)
            loss_collect["SimMax_Foreground_intra"] = (self.loss_weight[0] * self.smaxloss(foreground))
            loss_collect["SimMax_background_intra"] = (self.loss_weight[1] * self.smaxloss(background))
            loss_collect["SimMin_intra_foreground_background"] = (self.loss_weight[2] * self.sminloss_intra(foreground, background))
        else:
            with torch.no_grad():
                bin_score_features = self.bin_score_modality_model(case_batch)
                _, binary_foreground, binary_background, binary_ame_map = self.bin_score_model(bin_score_features, map_collect_binary)

            binary_ame_map = self.normalize_map(binary_ame_map)
            map_collect_multi = torch.stack(map_collect_multi, dim=0)
            map_collect = binary_ame_map * map_collect_multi
            map_collect = map_collect.unbind(0)
            map_collect = [map_collect[i] for i in range(len(map_collect))]
            
            _, foreground, background, multi_ame_map = self.model(modality_features, map_collect)
        
            loss_collect["SimMax_Foreground_intra"] = (self.loss_weight[0] * self.smaxloss(foreground))
            loss_collect["SimMax_background_intra"] = (self.loss_weight[1] * self.smaxloss(background))
            loss_collect["SimMin_intra_foreground_background"] = (self.loss_weight[2] * self.sminloss_intra(foreground, background))
            loss_collect["SimMMin_inter_foreground"] = (self.loss_weight[3] * self.sminloss_inter(foreground, foreground))
            loss_collect["Aggrement_loss"] = (self.loss_weight[4] * self.aggrementloss(binary_ame_map, multi_ame_map))

        for k, l in loss_collect.items():
            loss += l

        return loss, loss_collect
    
    def val(self):
        """Validation"""
        self.model.eval()
        self.modality_model.eval()
            
        val_bar = self.val_loader
        total_loss, total_num = 0.0, 0
        clloss_epoch = {}

        with torch.no_grad():
            for idx, (case_batch, label_batch) in enumerate(val_bar):
                case_batch = case_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                pred_binary, pred_multi, map_collect_binary, map_collect_multi = self.step(case_batch, label_batch)
                modality_features = self.modality_model(case_batch)
                clloss, clloss_collect = self.score_step(case_batch, modality_features, label_batch, 
                                                          map_collect_binary, map_collect_multi)

                total_num += case_batch.size(0)
                total_loss += clloss.item() * case_batch.size(0)

                for k, v in clloss_collect.items():
                    clloss_epoch[k] = clloss_epoch.get(k, 0.0) + v.item() * case_batch.size(0)

        for k in clloss_epoch:
            clloss_epoch[k] /= total_num

        return total_loss / total_num


def helper_save_model(round, client, model, path, val_loss, local_best=None):
    save_path = path + "_client_" + str(client) + ".pth"
    torch.save({
        'round': round,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
        'local_best': local_best
    }, save_path)
    print("Model saved at: ", save_path)


def load_pretrained_models(client_list, task, device, agg_net_args):
    """Load all pretrained models once at the beginning"""
    all_pretrained_models = {}
    
    for client in client_list:
        pretrained_models = {}
        
        # Load binary classifier
        binary_model = Res18_Classifier(num_classes=1)
        if agg_net_args.bin_pretrained_paths and str(client) in agg_net_args.bin_pretrained_paths:
            binary_model.load_pretrain_weight(agg_net_args.bin_pretrained_paths[str(client)])
            print(f"Loaded pretrained binary classifier for client {client}")
        else:
            raise Exception(f"No pretrained binary classifier found for client {client}")
        
        # Load binary modality model
        binary_modality_model = SimpleUNet(in_channels=3)
        if agg_net_args.bin_modality_pretrained_paths and str(client) in agg_net_args.bin_modality_pretrained_paths:
            checkpoint = torch.load(agg_net_args.bin_modality_pretrained_paths[str(client)], map_location=device)
            binary_modality_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded pretrained binary modality model for client {client}")
        else:
            raise Exception(f"No pretrained binary modality model found for client {client}")
        
        # Freeze both models
        for param in binary_model.parameters():
            param.requires_grad = False
        for param in binary_modality_model.parameters():
            param.requires_grad = False
        
        binary_model.to(device).eval()
        binary_modality_model.to(device).eval()
        
        pretrained_models['binary_model'] = binary_model
        pretrained_models['binary_modality_model'] = binary_modality_model
        
        # Load multiclass models if needed
        if task == "multiclass":
            # Load multiclass classifier
            multi_model = Res18_Classifier(num_classes=2)
            if agg_net_args.multi_pretrained_paths and str(client) in agg_net_args.multi_pretrained_paths:
                multi_model.load_pretrain_weight(agg_net_args.multi_pretrained_paths[str(client)])
                print(f"Loaded pretrained multiclass classifier for client {client}")
            else:
                raise Exception(f"No pretrained multiclass classifier found for client {client}")
            
            # Load multiclass modality model
            multi_modality_model = SimpleUNet(in_channels=3)
            if agg_net_args.multi_modality_pretrained_paths and str(client) in agg_net_args.multi_modality_pretrained_paths:
                checkpoint = torch.load(agg_net_args.multi_modality_pretrained_paths[str(client)], map_location=device)
                multi_modality_model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded pretrained multiclass modality model for client {client}")
            else:
                raise Exception(f"No pretrained multiclass modality model found for client {client}")
            
            # Load binary score model
            bin_score_model = Res_Scoring()
            if agg_net_args.bin_score_pretrained_paths and str(client) in agg_net_args.bin_score_pretrained_paths:
                checkpoint = torch.load(agg_net_args.bin_score_pretrained_paths[str(client)], map_location=device)
                bin_score_model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded pretrained binary score model for client {client}")
            else:
                raise Exception(f"No pretrained binary score model found for client {client}")
            
            # Load binary score modality model
            bin_score_modality_model = SimpleUNet(in_channels=3)
            if agg_net_args.bin_score_modality_pretrained_paths and str(client) in agg_net_args.bin_score_modality_pretrained_paths:
                checkpoint = torch.load(agg_net_args.bin_score_modality_pretrained_paths[str(client)], map_location=device)
                bin_score_modality_model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded pretrained binary score modality model for client {client}")
            else:
                raise Exception(f"No pretrained binary score modality model found for client {client}")
            
            # Freeze all models
            for param in multi_model.parameters():
                param.requires_grad = False
            for param in multi_modality_model.parameters():
                param.requires_grad = False
            for param in bin_score_model.parameters():
                param.requires_grad = False
            for param in bin_score_modality_model.parameters():
                param.requires_grad = False
            
            multi_model.to(device).eval()
            multi_modality_model.to(device).eval()
            bin_score_model.to(device).eval()
            bin_score_modality_model.to(device).eval()
            
            pretrained_models['multi_model'] = multi_model
            pretrained_models['multi_modality_model'] = multi_modality_model
            pretrained_models['bin_score_model'] = bin_score_model
            pretrained_models['bin_score_modality_model'] = bin_score_modality_model
        
        all_pretrained_models[client] = pretrained_models
    
    return all_pretrained_models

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


def federated_train_agg_net_statistical_prototypes(args):
    """
    Federated aggregation network training with statistical prototype alignment
    """
    
    # Setup save directory
    temp_path = ""
    for client in args.clients:
        temp_path = str(client) + "_" + temp_path
    model_save_path = args.save_dir + temp_path + "/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)
    
    # Save configuration
    config_dict = {
        'alignment_type': args.alignment_type,
        'alignment_weight': args.alignment_weight,
        'clients': args.clients,
        'num_rounds': args.num_rounds,
        'task': args.task,
        'num_classes': args.num_classes
    }
    with open(model_save_path + "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    df = pd.read_csv(args.csv_path)
    device = torch.device(args.device)
    
    if args.task == 'binary':
        config = {
            'dataset': 'brats',
            'task': 'binary',
            'combine': None,
            'clients': {
                "4": ["flair"],
                "6": ["flair", "t1ce"],
                "13": ["t1ce", "t2"],
                "20": ["flair", "t2"],
            }
        }
    else:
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
    
    # Build pretrained model paths dynamically (like in original file)
    # If paths are not dicts, construct them from base directories
    if args.bin_pretrained_dir:
        args.bin_pretrained_paths = {}
        for client in args.clients:
            args.bin_pretrained_paths[str(client)] = os.path.join(
                args.bin_pretrained_dir, temp_path, f"_personalized_unet_client_{client}.pth"
            )
    
    if args.bin_modality_pretrained_dir:
        args.bin_modality_pretrained_paths = {}
        for client in args.clients:
            args.bin_modality_pretrained_paths[str(client)] = os.path.join(
                args.bin_modality_pretrained_dir, temp_path, f"_personalized_modality_client_{client}.pth"
            )
    
    if args.multi_pretrained_dir:
        args.multi_pretrained_paths = {}
        for client in args.clients:
            args.multi_pretrained_paths[str(client)] = os.path.join(
                args.multi_pretrained_dir, temp_path, f"_personalized_unet_client_{client}.pth"
            )
    
    if args.multi_modality_pretrained_dir:
        args.multi_modality_pretrained_paths = {}
        for client in args.clients:
            args.multi_modality_pretrained_paths[str(client)] = os.path.join(
                args.multi_modality_pretrained_dir, temp_path, f"_personalized_modality_client_{client}.pth"
            )
    
    if args.bin_score_pretrained_dir:
        args.bin_score_pretrained_paths = {}
        for client in args.clients:
            args.bin_score_pretrained_paths[str(client)] = os.path.join(
                args.bin_score_pretrained_dir, temp_path, f"_personalized_scoring_client_{client}.pth"
            )
    
    if args.bin_score_modality_pretrained_dir:
        args.bin_score_modality_pretrained_paths = {}
        for client in args.clients:
            args.bin_score_modality_pretrained_paths[str(client)] = os.path.join(
                args.bin_score_modality_pretrained_dir, temp_path, f"_personalized_modality_client_{client}.pth"
            )
    
    # Load all pretrained models (frozen)
    print("=" * 80)
    print("Loading pretrained models (one-time operation)...")
    print("=" * 80)
    all_pretrained_models = load_pretrained_models(args.clients, args.task, device, args)
    print("=" * 80)
    
    # Initialize global aggregation network
    global_agg_net = Res_Scoring().to(device)
    
    # Initialize local modality models and alignment losses
    local_modality_models = {}
    local_alignment_losses = {}
    
    for client in args.clients:
        local_modality_models[client] = SimpleUNet(in_channels=3).to(device)
        
        # Create statistical prototype alignment loss based on type
        if args.alignment_type == 'statistics':
            local_alignment_losses[client] = FeatureStatisticsAlignmentLoss(num_channels=3).to(device)
        elif args.alignment_type == 'higher_order':
            local_alignment_losses[client] = HigherOrderStatisticsAlignmentLoss(
                num_channels=3,
                use_skewness=True,
                use_kurtosis=True,
                use_percentiles=True,
                use_energy=True,
                use_correlation=True
            ).to(device)
        elif args.alignment_type == 'histogram':
            local_alignment_losses[client] = HistogramPrototypeAlignmentLoss(
                num_channels=3,
                num_bins=32
            ).to(device)
        elif args.alignment_type == 'spectral':
            local_alignment_losses[client] = SpectralPrototypeAlignmentLoss(
                num_channels=3,
                num_freq_bands=8
            ).to(device)
        elif args.alignment_type == 'all_stats':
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
    
    for client in args.clients:
        train_df = df[(df['client_id'] == client) & (df['split'] == "train")].reset_index(drop=True)
        num_train_samples_clients.append(len(train_df))
        train_dataset = ImageDataset(train_df, args.img_size, config, mode='train', client_id=client)
        train_dataloaders[client] = DataLoader(train_dataset, batch_size=args.batch_size, 
                                               shuffle=True, num_workers=args.num_workers, pin_memory=True)
        
        val_df = df[(df['client_id'] == client) & (df['split'] == "val")].reset_index(drop=True)
        val_dataset = ImageDataset(val_df, args.img_size, config, mode='val', client_id=client)
        val_dataloaders[client] = DataLoader(val_dataset, batch_size=args.batch_size, 
                                             shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    best_local_val_loss = {client: float('inf') for client in args.clients}
    start_round = 0
    
    # Load checkpoint if specified
    if args.checkpoint is not None:
        print("helllo")
        start_round = args.checkpoint + 1
        checkpoint_path = model_save_path + f"_scoring_round_{args.checkpoint}_client_global.pth"
        
        if os.path.exists(checkpoint_path):
            print(f"\n{'='*60}")
            print(f"Loading checkpoint from round {args.checkpoint}")
            print(f"{'='*60}")
            
            checkpoint_dict = torch.load(checkpoint_path, map_location=device)
            global_agg_net.load_state_dict(checkpoint_dict['model_state_dict'])
            
            if 'local_best' in checkpoint_dict:
                local_best_list = checkpoint_dict['local_best']
                for i, client in enumerate(args.clients):
                    if i < len(local_best_list):
                        best_local_val_loss[client] = local_best_list[i]
            
            print(f"Loaded global aggregation network from round {args.checkpoint}")
            print(f"Resuming training from round {start_round}")
            
            # Load local modality models and alignment losses
            for client in args.clients:
                modality_checkpoint_path = model_save_path + f"_modality_round_{args.checkpoint}_client_{client}.pth"
                
                if os.path.exists(modality_checkpoint_path):
                    modality_checkpoint = torch.load(modality_checkpoint_path, map_location=device)
                    local_modality_models[client].load_state_dict(modality_checkpoint['model_state_dict'])
                    print(f"Loaded modality model for client {client}")
                    
                    # Load alignment loss state if exists
                    if 'alignment_state_dict' in modality_checkpoint:
                        local_alignment_losses[client].load_state_dict(modality_checkpoint['alignment_state_dict'])
                        print(f"Loaded alignment loss for client {client}")
                    
                    # Update best local loss
                    if 'val_loss' in modality_checkpoint:
                        if modality_checkpoint['val_loss'] < best_local_val_loss[client]:
                            best_local_val_loss[client] = modality_checkpoint['val_loss']
                else:
                    print(f"Warning: No modality checkpoint found for client {client} at round {args.checkpoint}")
            
            print(f"{'='*60}\n")
        else:
            print(f"Warning: Checkpoint {checkpoint_path} not found, starting from scratch")
            start_round = 0
    
    # Training loop
    weights = np.array(num_train_samples_clients) / np.sum(num_train_samples_clients)
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    
    for round in range(start_round, args.num_rounds):
        if round % 5 == 0:
            torch.cuda.empty_cache()
        
        print(f"\n{'='*60}\nRound {round+1}/{args.num_rounds}\n{'='*60}")
        
        # Client training
        client_agg_nets = [copy.deepcopy(global_agg_net) for _ in range(len(args.clients))]
        client_statistics = []
        
        for i, client_id in enumerate(args.clients):
            print(f"\nTraining Client {client_id}...")
            
            # Create trainer
            trainer = AggNetWithStatisticalPrototypes(
                args=args,
                model=client_agg_nets[i],
                modality_model=local_modality_models[client_id],
                alignment_loss=local_alignment_losses[client_id],
                train_loader=train_dataloaders[client_id],
                val_loader=val_dataloaders[client_id],
                client_id=client_id,
                pretrained_models=all_pretrained_models[client_id],
                alignment_weight=args.alignment_weight
            )
            
            # Train
            result = trainer.train(epoch=round, collect_stats=True)
            client_statistics.append(result['statistics'])
            
            print(f"Client {client_id} - Agg Loss: {result['agg_loss']:.4f}, "
                  f"Align Loss: {result['alignment_loss']:.4f}")
            
            # Validate
            val_loss = trainer.val()
            print(f"Client {client_id} - Val Loss: {val_loss:.4f}")
            
            # Save best local models
            if val_loss < best_local_val_loss[client_id]:
                best_local_val_loss[client_id] = val_loss
                print(f"New best model for client {client_id}!")
                helper_save_model(round, client_id, client_agg_nets[i], 
                                model_save_path + "_personalized_scoring", val_loss, local_best=True)
                helper_save_model(round, client_id, local_modality_models[client_id],
                                model_save_path + "_personalized_modality", val_loss, local_best=True)

        # Server aggregation
        print("\nAggregating models...")
        global_agg_net = aggregate_models(client_agg_nets, weights_tensor, device)
        
        # Aggregate statistical prototypes
        global_stats = aggregate_statistics(client_statistics, weights)
        if global_stats is not None:
            print(f"Aggregated {len(global_stats)} statistical prototypes")
            for client_id in args.clients:
                local_alignment_losses[client_id].update_global_statistics(global_stats)
        
        # Save checkpoint every 5 rounds
        if round % 5 == 0:
            torch.save({
                'round': round,
                'model_state_dict': global_agg_net.state_dict(),
                'val_loss': 0.0,
                'local_best': [best_local_val_loss[c] for c in args.clients]
            }, model_save_path + f"_scoring_round_{round}_client_global.pth")
            print(f"Saved global scoring model checkpoint at round {round}")
            
            for client_id in args.clients:
                modality_save_path = model_save_path + f"_modality_round_{round}_client_{client_id}.pth"
                torch.save({
                    'round': round,
                    'model_state_dict': local_modality_models[client_id].state_dict(),
                    'alignment_state_dict': local_alignment_losses[client_id].state_dict(),
                    'val_loss': best_local_val_loss[client_id],
                }, modality_save_path)
                print(f"Saved modality model and alignment loss for client {client_id} at round {round}")
            
            # Remove old checkpoints (keep only last 2)
            if round >= 10:
                old_round = round - 10
                old_unet_path = model_save_path + f"_scoring_round_{old_round}_client_global.pth"
                if os.path.exists(old_unet_path):
                    os.remove(old_unet_path)
                    print(f"Removed old scoring checkpoint from round {old_round}")
                
                for client_id in args.clients:
                    old_modality_path = model_save_path + f"_modality_round_{old_round}_client_{client_id}.pth"
                    if os.path.exists(old_modality_path):
                        os.remove(old_modality_path)
                        print(f"Removed old modality checkpoint for client {client_id} from round {old_round}")
    
    print("\nTraining completed!")
    for client_id in args.clients:
        print(f"Client {client_id} best val loss: {best_local_val_loss[client_id]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Basic args
    parser.add_argument('--clients', type=str, default="4,6,13,20")
    parser.add_argument('--num_rounds', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=5, help="Local epochs per round")
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--save_dir', type=str, default='./checkpoints/agg_net_stat_proto/')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--checkpoint', type=int, default=None, 
                       help='Round number to resume from (e.g., 50 to resume from round 50 checkpoint)')
    
    # Task settings
    parser.add_argument('--task', type=str, default='binary', choices=['binary', 'multiclass'])
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--loss_weight', type=float, nargs='+', default=None)
    
    # Alignment settings
    parser.add_argument('--alignment_type', type=str, default='higher_order',
                       choices=['statistics', 'higher_order', 'histogram', 'spectral', 'all_stats'])
    parser.add_argument('--alignment_weight', type=float, default=0.1)
    
    # Pretrained model base directories (will auto-construct paths)
    parser.add_argument('--bin_pretrained_dir', type=str, default=None,
                       help='Base directory for binary classifier models')
    parser.add_argument('--bin_modality_pretrained_dir', type=str, default=None,
                       help='Base directory for binary modality models')
    parser.add_argument('--multi_pretrained_dir', type=str, default=None,
                       help='Base directory for multiclass classifier models')
    parser.add_argument('--multi_modality_pretrained_dir', type=str, default=None,
                       help='Base directory for multiclass modality models')
    parser.add_argument('--bin_score_pretrained_dir', type=str, default=None,
                       help='Base directory for binary score models')
    parser.add_argument('--bin_score_modality_pretrained_dir', type=str, default=None,
                       help='Base directory for binary score modality models')
    
    args = parser.parse_args()
    
    # Parse clients
    args.clients = [int(c) for c in args.clients.split(',')]
    
    federated_train_agg_net_statistical_prototypes(args)
