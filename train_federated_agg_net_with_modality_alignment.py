"""
Federated Aggregation Network Training with Modality Alignment

This script extends train_federated_cnet_erd_binaryagg_net_client_specific_pretrained_optimized.py
with modality alignment losses for the local modality models being trained alongside the aggregation network.

Key Features:
1. Trains aggregation network (Res_Scoring) + local modality models (SimpleUNet)
2. Uses client-specific pretrained models (frozen) for supervision
3. Adds modality alignment to encourage similar features across clients
4. Server aggregates both aggregation network and alignment parameters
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
    CombinedModalityAlignmentLoss
)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True


class AggNetWithAlignment(object):
    """Aggregation network training with modality alignment"""

    def __init__(self, args, model, modality_model, alignment_loss, train_loader, val_loader, 
                 client_id, pretrained_models, alignment_weight=0.1):
        """
        Args:
            alignment_loss: Alignment loss module for modality features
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
        """Train with modality alignment"""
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
                
                # Alignment loss (encourage similar features across clients)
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
                if collect_stats and isinstance(self.alignment_loss, (FeatureStatisticsAlignmentLoss, CombinedModalityAlignmentLoss)):
                    with torch.no_grad():
                        if isinstance(self.alignment_loss, CombinedModalityAlignmentLoss):
                            local_stats = self.alignment_loss.get_local_statistics(modality_features)
                        else:
                            local_stats = self.alignment_loss.compute_local_statistics(modality_features)
                        if local_stats is not None:
                            stats_to_aggregate.append(local_stats)
            
            for k in clloss_epoch.keys():
                clloss_epoch[k] = clloss_epoch[k] / total_num

        avg_stats = None
        if stats_to_aggregate:
            avg_stats = {
                'mean': torch.stack([s['mean'] for s in stats_to_aggregate]).mean(dim=0),
                'std': torch.stack([s['std'] for s in stats_to_aggregate]).mean(dim=0)
            }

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
        
        pretrained_models['binary_model'] = binary_model.to(device).eval()
        pretrained_models['binary_modality_model'] = binary_modality_model.to(device).eval()
        
        # For multiclass task, load additional models
        if task != "binary":
            multi_model = Res18_Classifier(num_classes=2)
            if agg_net_args.multi_pretrained_paths and str(client) in agg_net_args.multi_pretrained_paths:
                multi_model.load_pretrain_weight(agg_net_args.multi_pretrained_paths[str(client)])
                print(f"Loaded pretrained multiclass classifier for client {client}")
            else:
                raise Exception(f"No pretrained multiclass classifier found for client {client}")
            
            multi_modality_model = SimpleUNet(in_channels=3)
            if agg_net_args.multi_modality_pretrained_paths and str(client) in agg_net_args.multi_modality_pretrained_paths:
                checkpoint = torch.load(agg_net_args.multi_modality_pretrained_paths[str(client)], map_location=device)
                multi_modality_model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded pretrained multiclass modality model for client {client}")
            else:
                raise Exception(f"No pretrained multiclass modality model found for client {client}")
            
            bin_score_model = Res_Scoring()
            if agg_net_args.bin_score_model_pretrained_paths and str(client) in agg_net_args.bin_score_model_pretrained_paths:
                bin_score_model.load_pretrain_weight(agg_net_args.bin_score_model_pretrained_paths[str(client)])
                print(f"Loaded pretrained binary score model for client {client}")
            else:
                raise Exception(f"No pretrained binary score model found for client {client}")
            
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
            
            pretrained_models['multi_model'] = multi_model.to(device).eval()
            pretrained_models['multi_modality_model'] = multi_modality_model.to(device).eval()
            pretrained_models['bin_score_model'] = bin_score_model.to(device).eval()
            pretrained_models['bin_score_modality_model'] = bin_score_modality_model.to(device).eval()
        
        all_pretrained_models[client] = pretrained_models
    
    print(f"\n✓ Successfully loaded all pretrained models for {len(client_list)} clients\n")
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


def aggregate_statistics(client_stats, weights):
    """Aggregate feature statistics from clients"""
    if not client_stats or all(s is None for s in client_stats):
        return None
    
    valid_stats = [(s, w) for s, w in zip(client_stats, weights) if s is not None]
    if not valid_stats:
        return None
    
    stats, stats_weights = zip(*valid_stats)
    stats_weights = torch.tensor(stats_weights)
    stats_weights = stats_weights / stats_weights.sum()
    
    global_mean = sum(w * s['mean'] for w, s in zip(stats_weights, stats))
    global_std = sum(w * s['std'] for w, s in zip(stats_weights, stats))
    
    return {'mean': global_mean, 'std': global_std}


def aggregate_alignment_modules(client_alignments, weights, device="cpu"):
    """Aggregate alignment loss modules (prototypes)"""
    if not client_alignments:
        return None
    
    global_alignment = copy.deepcopy(client_alignments[0])
    global_alignment.to(device)
    
    if hasattr(global_alignment, 'prototypes') or (hasattr(global_alignment, 'proto_loss') and hasattr(global_alignment.proto_loss, 'prototypes')):
        if hasattr(global_alignment, 'prototypes'):
            proto_param = global_alignment.prototypes
        else:
            proto_param = global_alignment.proto_loss.prototypes
        
        proto_param.data = torch.zeros_like(proto_param.data)
        
        for client_align, weight in zip(client_alignments, weights):
            if hasattr(client_align, 'prototypes'):
                client_proto = client_align.prototypes
            else:
                client_proto = client_align.proto_loss.prototypes
            proto_param.data += weight * client_proto.data
    
    return global_alignment


def train(method="FedAvg", csv_path=None, client_list=None, num_rounds=200, device=0, 
          img_size=None, checkpoint=None, batch_size=8, num_workers=4, patience=20, 
          starting_lr=1e-3, task='binary', save_dir=None,
          bin_pretrained_dir=None, bin_modality_pretrained_dir=None,
          multi_pretrained_dir=None, multi_modality_pretrained_dir=None,
          bin_score_model_pretrained_dir=None, bin_score_modality_pretrained_dir=None,
          alignment_type='combined', alignment_weight=0.1):
    """
    Federated training of aggregation network with modality alignment
    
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
        'task': task,
        'alignment_type': alignment_type,
        'alignment_weight': alignment_weight,
        'clients': client_list,
        'num_rounds': num_rounds,
        'batch_size': batch_size,
        'learning_rate': starting_lr
    }
    with open(model_save_path + "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    # Setup aggregation network args
    agg_net_args = argparse.Namespace()
    agg_net_args.epochs = 5
    agg_net_args.batch_size = 128
    agg_net_args.num_classes = 2
    agg_net_args.task = task
    agg_net_args.learning_rate = 0.0005
    agg_net_args.device = device
    agg_net_args.loss_weight = [1.0, 1.0, 1.0, 1.0, 5.0]
    
    # Build pretrained model paths
    agg_net_args.bin_pretrained_paths = {}
    agg_net_args.bin_modality_pretrained_paths = {}
    agg_net_args.multi_pretrained_paths = {}
    agg_net_args.multi_modality_pretrained_paths = {}
    agg_net_args.bin_score_model_pretrained_paths = {}
    agg_net_args.bin_score_modality_pretrained_paths = {}
    
    for client in client_list:
        if bin_pretrained_dir:
            agg_net_args.bin_pretrained_paths[str(client)] = os.path.join(
                bin_pretrained_dir,temp_path, f"_personalized_unet_client_{client}.pth"
            )
        if bin_modality_pretrained_dir:
            agg_net_args.bin_modality_pretrained_paths[str(client)] = os.path.join(
                bin_modality_pretrained_dir,temp_path, f"_personalized_modality_client_{client}.pth"
            )
        if multi_pretrained_dir:
            agg_net_args.multi_pretrained_paths[str(client)] = os.path.join(
                multi_pretrained_dir,temp_path, f"_personalized_unet_client_{client}.pth"
            )
        if multi_modality_pretrained_dir:
            agg_net_args.multi_modality_pretrained_paths[str(client)] = os.path.join(
                multi_modality_pretrained_dir,temp_path, f"_personalized_modality_client_{client}.pth"
            )
        if bin_score_model_pretrained_dir:
            agg_net_args.bin_score_model_pretrained_paths[str(client)] = os.path.join(
                bin_score_model_pretrained_dir, temp_path, f"_personalized_scoring_client_{client}.pth"
            )
        if bin_score_modality_pretrained_dir:
            agg_net_args.bin_score_modality_pretrained_paths[str(client)] = os.path.join(
                bin_score_modality_pretrained_dir, temp_path, f"_personalized_modality_client_{client}.pth"
            )

    # Load all pretrained models once
    print("=" * 80)
    print("Loading pretrained models (one-time operation)...")
    print("=" * 80)
    all_pretrained_models = load_pretrained_models(client_list, task, device, agg_net_args)
    print("=" * 80)

    df = pd.read_csv(csv_path)
    
    # Load configuration
    if task == 'binary':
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
    
    global_unet = Res_Scoring().to(device)
    
    # Create local modality models and alignment losses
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

    best_loss = float('inf')
    rounds_since_improvement = 0
    start_round = 0
    local_losses_before = [[float('inf')] for _ in range(len(client_list))]
    
    # Track best loss for each client (for personalized models)
    best_local_loss = {client: float('inf') for client in client_list}
    
    # Load checkpoint if specified
    if checkpoint is not None:
        start_round = checkpoint + 1
        checkpoint_path = model_save_path + f"_scoring_round_{checkpoint}_client_global.pth"
        if os.path.exists(checkpoint_path):
            checkpoint_dict = torch.load(checkpoint_path)
            global_unet.load_state_dict(checkpoint_dict['model_state_dict'])
            best_loss = checkpoint_dict.get('val_loss', float('inf'))
            local_losses_before = checkpoint_dict.get('local_best', local_losses_before)
            print(f"Loaded global scoring model from round {checkpoint}, Val Loss: {best_loss:.4f}")
            
            # Load local modality models and alignment losses
            for client in client_list:
                modality_checkpoint_path = model_save_path + f"_modality_round_{checkpoint}_client_{client}.pth"
                if os.path.exists(modality_checkpoint_path):
                    modality_checkpoint = torch.load(modality_checkpoint_path)
                    local_modality_models[client].load_state_dict(modality_checkpoint['model_state_dict'])
                    print(f"Loaded modality model for client {client} from round {checkpoint}")
                    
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
        
        for param in global_unet.parameters():
            param.requires_grad = False
        global_unet.to(device)

        for i, client_id in enumerate(client_list):
            print(f"\nTraining Client {client_id}...")
            
            client_unet = client_unets[i].to(device)
            client_modality_model = local_modality_models[client_id].to(device)
            client_alignment = local_alignment_losses[client_id].to(device)
            
            aggregation_net = AggNetWithAlignment(
                agg_net_args,
                model=client_unet,
                modality_model=client_modality_model,
                alignment_loss=client_alignment,
                train_loader=train_dataloaders[client_id],
                val_loader=val_dataloaders[client_id],
                client_id=client_id,
                pretrained_models=all_pretrained_models[client_id],
                alignment_weight=alignment_weight
            )

            result = aggregation_net.train(epoch=agg_net_args.epochs, collect_stats=True)
            train_results.append(result)
            client_statistics.append(result['statistics'])
            
            print(f"Client {client_id} - Agg Loss: {result['agg_loss']:.4f}, "
                  f"Align Loss: {result['alignment_loss']:.4f}")

            val_loss_client = aggregation_net.val()
            print(f"Client {client_id} - Val Loss: {val_loss_client:.4f}")
            
            # Save personalized models if this is the best for this client
            if val_loss_client < best_local_loss[client_id]:
                best_local_loss[client_id] = val_loss_client
                print(f"New best personalized model for client {client_id}! Loss: {val_loss_client:.4f}")
                
                # Save personalized scoring model
                torch.save({
                    'round': round,
                    'model_state_dict': client_unet.state_dict(),
                    'val_loss': val_loss_client
                }, model_save_path + f"_personalized_scoring_client_{client_id}.pth")
                
                # Save personalized modality model
                torch.save({
                    'round': round,
                    'model_state_dict': client_modality_model.state_dict(),
                    'val_loss': val_loss_client
                }, model_save_path + f"_personalized_modality_client_{client_id}.pth")
                
                # Save alignment loss state
                torch.save({
                    'round': round,
                    'alignment_state_dict': client_alignment.state_dict(),
                    'val_loss': val_loss_client
                }, model_save_path + f"_personalized_alignment_client_{client_id}.pth")

            local_losses_before[i].append(val_loss_client)

        # Server aggregation
        print("\nAggregating models...")
        
        # Aggregate scoring network
        global_unet = aggregate_models(client_unets, weights_tensor, device)
        
        # Aggregate statistics
        if alignment_type in ['statistics', 'combined']:
            global_stats = aggregate_statistics(client_statistics, weights)
            if global_stats is not None:
                print(f"Global stats - Mean: {global_stats['mean'].mean():.4f}, Std: {global_stats['std'].mean():.4f}")
                
                for client_id in client_list:
                    if isinstance(local_alignment_losses[client_id], CombinedModalityAlignmentLoss):
                        local_alignment_losses[client_id].update_from_server(global_stats=global_stats)
                    else:
                        local_alignment_losses[client_id].update_global_statistics(global_stats)
        
        # Aggregate prototypes
        if alignment_type in ['prototypes', 'combined']:
            alignment_list = [local_alignment_losses[c] for c in client_list]
            global_alignment = aggregate_alignment_modules(alignment_list, weights_tensor, device)
            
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
        val_loss = 0.0

        for client in client_list:
            aggregation_net = AggNetWithAlignment(
                agg_net_args,
                model=global_unet,
                modality_model=local_modality_models[client],
                alignment_loss=local_alignment_losses[client],
                train_loader=None,
                val_loader=val_dataloaders[client],
                client_id=client,
                pretrained_models=all_pretrained_models[client],
                alignment_weight=alignment_weight
            )
            val_loss_client = aggregation_net.val()
            val_loss += val_loss_client

        val_loss /= len(client_list)
        print(f"\nGlobal Val Loss: {val_loss:.4f}")
            
        if val_loss < best_loss:
            best_loss = val_loss
            print(f"New best model! Loss: {best_loss:.4f}")
            rounds_since_improvement = 0
            
            # Save best model
            torch.save({
                'round': round,
                'model_state_dict': global_unet.state_dict(),
                'val_loss': best_loss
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
            torch.save({
                'round': round,
                'model_state_dict': global_unet.state_dict(),
                'val_loss': val_loss,
                'local_best': local_losses_before
            }, model_save_path + f"_scoring_round_{round}_client_global.pth")
            print(f"Saved global scoring model checkpoint at round {round}")
            
            for client_id in client_list:
                modality_save_path = model_save_path + f"_modality_round_{round}_client_{client_id}.pth"
                torch.save({
                    'round': round,
                    'model_state_dict': local_modality_models[client_id].state_dict(),
                    'alignment_state_dict': local_alignment_losses[client_id].state_dict(),
                    'val_loss': val_loss,
                }, modality_save_path)
                print(f"Saved modality model and alignment loss for client {client_id} at round {round}")
            
            # Remove old checkpoints
            if round >= 10:
                old_round = round - 10
                old_unet_path = model_save_path + f"_scoring_round_{old_round}_client_global.pth"
                if os.path.exists(old_unet_path):
                    os.remove(old_unet_path)
                    print(f"Removed old scoring checkpoint from round {old_round}")
                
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
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--starting_lr', type=float, default=1e-3)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--task', type=str, default='binary', choices=['binary', 'multiclass'])
    parser.add_argument('--save_dir', type=str, default="/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_with_alignment/")
    
    # Pretrained model directories
    parser.add_argument('--bin_pretrained_dir', type=str, default=None)
    parser.add_argument('--bin_modality_pretrained_dir', type=str, default=None)
    parser.add_argument('--multi_pretrained_dir', type=str, default=None)
    parser.add_argument('--multi_modality_pretrained_dir', type=str, default=None)
    parser.add_argument('--bin_score_model_pretrained_dir', type=str, default=None)
    parser.add_argument('--bin_score_modality_pretrained_dir', type=str, default=None)
    
    # Alignment parameters
    parser.add_argument('--alignment_type', type=str, default='combined', choices=['statistics', 'prototypes', 'combined'])
    parser.add_argument('--alignment_weight', type=float, default=0.1)
    
    args = parser.parse_args()
    
    client_list = ast.literal_eval(args.clients)
    img_size = ast.literal_eval(args.img_size)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    
    print(f"Using device: {device}")
    print(f"Task: {args.task}")
    print(f"Alignment type: {args.alignment_type}")
    print(f"Alignment weight: {args.alignment_weight}")
    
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
        task=args.task,
        save_dir=args.save_dir,
        bin_pretrained_dir=args.bin_pretrained_dir,
        bin_modality_pretrained_dir=args.bin_modality_pretrained_dir,
        multi_pretrained_dir=args.multi_pretrained_dir,
        multi_modality_pretrained_dir=args.multi_modality_pretrained_dir,
        bin_score_model_pretrained_dir=args.bin_score_model_pretrained_dir,
        bin_score_modality_pretrained_dir=args.bin_score_modality_pretrained_dir,
        alignment_type=args.alignment_type,
        alignment_weight=args.alignment_weight
    )
