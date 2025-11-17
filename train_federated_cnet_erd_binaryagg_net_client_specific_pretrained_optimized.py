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
import torch.distributed as dist
import torch.multiprocessing as mp
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from torch.nn.parallel import DistributedDataParallel as DDP
from dataset_personalized import ImageDataset
from models import *
from loss import *
from sklearn.metrics import roc_auc_score, confusion_matrix
import json




torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True




class AggNet(object):

    def __init__(self, args, model, modality_model, train_loader, val_loader, client_id, pretrained_models):
        """
        Args:
            pretrained_models: Dictionary containing all pretrained models for this client
                - For binary task: {'binary_model', 'binary_modality_model'}
                - For multiclass task: all 6 models
        """

        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.num_classes = args.num_classes
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.client_id = client_id
        self.task = args.task  # 'binary' or 'multiclass'
        self.lr = args.learning_rate
        self.model = model
        self.modality_model = modality_model  # This is for training the aggregation network
        self.device = args.device
        self.loss_weight = args.loss_weight if args.loss_weight is not None else [1.0, 1.0, 1.0, 1.0, 5.0] 

        # Use pre-loaded pretrained models instead of loading them here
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
        self.aggrementloss=AggrementLoss().to(self.device)

    def train(self, epoch):
        self.model.train()
        self.modality_model.train()

        train_bar = self.train_loader
        total_loss, total_num = 0.0, 0
        clloss_epoch={}
        for epoch in range(1, self.epochs + 1):
            for idx, (case_batch, label_batch) in enumerate(train_bar):

                case_batch = case_batch.to(self.device)
                label_batch = label_batch.to(self.device)
                
                # Get predictions from pretrained models (client-specific)
                pred_binary, pred_multi, map_collect_binary, map_collect_multi = self.step(case_batch, label_batch)
            
                # Zero gradients for both optimizers
                self.score_optimizer.zero_grad()
                self.modality_optimizer.zero_grad()
                
                # Pass raw case_batch through local modality model, then to aggregation network
                modality_features = self.modality_model(case_batch)
                clloss, clloss_collect = self.score_step(case_batch, modality_features, label_batch, map_collect_binary, map_collect_multi)
                
                # Backward pass (gradients flow through both models)
                clloss.backward()
                
                # Update both models
                self.score_optimizer.step()
                self.modality_optimizer.step()

                total_num += case_batch.size(0)
                total_loss += (clloss.item()) * case_batch.size(0)
                for k, v in {**clloss_collect}.items():
                    clloss_epoch[k] = (clloss_epoch.get(k, 0)) + v.item()* case_batch.size(0)
            
            for k in clloss_epoch.keys():
                clloss_epoch[k] = clloss_epoch[k] / total_num

        return total_loss / total_num

    def step(self, case_batch, label_batch):
        """
        Pass raw data through client-specific pretrained modality models and classifiers.
        For binary task: case_batch -> binary_modality_model -> binary_model
        For multiclass task: case_batch -> binary_modality_model -> binary_model 
                            AND case_batch -> multi_modality_model -> multi_model
        """
        # Binary path: use client-specific pretrained binary modality model + binary classifier
        with torch.no_grad():
            binary_features = self.binary_modality_model(case_batch)
            logits_collect_binary, map_collect_binary = self.binary_model(binary_features)
        pred_binary = torch.sigmoid(logits_collect_binary[-1])

        if self.task == "binary":
            return pred_binary.cpu(), None, map_collect_binary, None
        
        else:
            # For multi-class task, also use client-specific pretrained multiclass modality model + multiclass classifier
            with torch.no_grad():
                multi_features = self.multi_modality_model(case_batch)
                logits_collect_multi, map_collect_multi = self.multi_model(multi_features)
            pred_multi = torch.sigmoid(logits_collect_multi[-1])
            return pred_binary.cpu(), pred_multi.cpu(), map_collect_binary, map_collect_multi


    def normalize_map(self, tensor):
        a1,a2,a3,a4=tensor.size()
        tensor = tensor.view(a1, a2, -1)
        tensor_min = (tensor.min(2, keepdim=True)[0])
        tensor_max = (tensor.max(2, keepdim=True)[0])
        tensor = (tensor - tensor_min) / (tensor_max - tensor_min + 1e-5)
        tensor = tensor.view(a1, a2, a3, a4)
        return tensor
    
    def score_step(self, case_batch, modality_features, label_batch, map_collect_binary, map_collect_multi):
        """
        Train aggregation network using:
        - case_batch: raw input (for pretrained bin_score_modality_model)
        - modality_features: from local modality model (for aggregation network)
        - maps from client-specific pretrained classifiers
        """
        loss = 0
        loss_collect = {}

        if self.task == "binary":
            _, foreground, background, binary_ame_map = self.model(modality_features, map_collect_binary)
            loss_collect["SimMax_Foreground_intra"] = (self.loss_weight[0]*self.smaxloss(foreground))
            loss_collect["SimMax_background_intra"] = (self.loss_weight[1]*self.smaxloss(background))
            loss_collect["SimMin_intra_foreground_background"] = (self.loss_weight[2]*self.sminloss_intra(foreground, background))

        else:
            # Use client-specific pretrained binary score modality model + binary score model (uses raw case_batch)
            with torch.no_grad():
                bin_score_features = self.bin_score_modality_model(case_batch)
                _, binary_foreground, binary_background, binary_ame_map = self.bin_score_model(bin_score_features, map_collect_binary)

            binary_ame_map = self.normalize_map(binary_ame_map)
            map_collect_multi = torch.stack(map_collect_multi, dim=0)
            map_collect= binary_ame_map * map_collect_multi
            map_collect = map_collect.unbind(0)
            map_collect=[map_collect[i] for i in range(len(map_collect))]
            # Use modality_features for the aggregation network
            _, foreground, background, multi_ame_map = self.model(modality_features, map_collect)
        
            loss_collect["SimMax_Foreground_intra"] = (self.loss_weight[0]*self.smaxloss(foreground))
            loss_collect["SimMax_background_intra"] = (self.loss_weight[1]*self.smaxloss(background))
            loss_collect["SimMin_intra_foreground_background"] = (self.loss_weight[2]*self.sminloss_intra(foreground, background))
            loss_collect["SimMMin_inter_foreground"] = (self.loss_weight[3]*self.sminloss_inter(foreground,foreground))
            loss_collect["Aggrement_loss"] = (self.loss_weight[4]*self.aggrementloss(binary_ame_map,multi_ame_map))

        for k, l in loss_collect.items():
            loss += l

        return loss, loss_collect
    
    def val(self):
        self.model.eval()
        self.modality_model.eval()
            
        val_bar = self.val_loader
        total_loss, total_num = 0.0, 0
        clloss_epoch = {}

        with torch.no_grad():
            for idx, (case_batch, label_batch) in enumerate(val_bar):
                case_batch = case_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                # Get predictions from client-specific pretrained models
                pred_binary, pred_multi, map_collect_binary, map_collect_multi = self.step(case_batch, label_batch)
                
                # Pass raw case_batch through local modality model, then to aggregation network
                modality_features = self.modality_model(case_batch)
                clloss, clloss_collect = self.score_step(case_batch, modality_features, label_batch, map_collect_binary, map_collect_multi)

                total_num += case_batch.size(0)
                total_loss += clloss.item() * case_batch.size(0)

                for k, v in clloss_collect.items():
                    clloss_epoch[k] = clloss_epoch.get(k, 0.0) + v.item() * case_batch.size(0)

        for k in clloss_epoch:
            clloss_epoch[k] /= total_num

        return total_loss / total_num


def helper_save_model(round, client, model, path, val_acc, local_best=None):
    save_path = path + "_client_" + str(client)+ ".pth"
    torch.save({
        'round': round,
        'model_state_dict': model.state_dict(),
        'val_acc': val_acc,
        'local_best': local_best
    }, save_path)
    print("Model saved at: ", save_path)

def helper_remove_model(path, round, client):
    remove_path = path + "_round_" + str(round) + "_client_" + str(client)+ ".pth"
    if os.path.exists(remove_path):
        os.remove(remove_path)
        print("Removed old model at: ", remove_path)


def load_pretrained_models(client_list, task, device, agg_net_args):
    """
    Load all pretrained models once at the beginning of training.
    Returns a dictionary mapping client_id -> pretrained_models dict
    """
    all_pretrained_models = {}
    
    for client in client_list:
        pretrained_models = {}
        
        # Load binary classifier (required for both binary and multiclass tasks)
        binary_model = Res18_Classifier(num_classes=1)
        if agg_net_args.bin_pretrained_paths and str(client) in agg_net_args.bin_pretrained_paths:
            binary_model.load_pretrain_weight(agg_net_args.bin_pretrained_paths[str(client)])
            print(f"Loaded pretrained binary classifier for client {client}")
        else:
            raise Exception(f"No pretrained binary classifier found for client {client}")
        
        # Load binary modality model (required for both tasks)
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
            if agg_net_args.bin_score_model_pretrained_paths and str(client) in agg_net_args.bin_score_model_pretrained_paths:
                bin_score_model.load_pretrain_weight(agg_net_args.bin_score_model_pretrained_paths[str(client)])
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
            
            # Freeze all additional models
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


def aggregate(client_models, weights, device="cpu"):
    global_model = copy.deepcopy(client_models[0])
    global_model.to(device)
    global_model.train()

    for global_param in global_model.parameters():
        global_param.data = torch.zeros_like(global_param.data)

    for client_model, weight in zip(client_models, weights):
        for global_param, client_param in zip(global_model.parameters(), client_model.parameters()):
            global_param.data += weight * client_param.data

    return global_model

def train(method="FedAvg", model=None, csv_path=None, client_list=None, num_rounds=200, global_model=None, device=0, img_size=None, checkpoint=None, batch_size=8, num_workers=4, temperature=0.07, patience=20, starting_lr=1e-3, task='binary', save_dir=None, 
          bin_pretrained_dir=None, bin_modality_pretrained_dir=None,
          multi_pretrained_dir=None, multi_modality_pretrained_dir=None,
          bin_score_model_pretrained_dir=None, bin_score_modality_pretrained_dir=None,
          pretrained_checkpoint_round=None,
          modality=None):
    """
    Args:
        bin_pretrained_dir: Directory containing client-specific binary classifier checkpoints
        bin_modality_pretrained_dir: Directory containing client-specific binary modality model checkpoints
        multi_pretrained_dir: Directory containing client-specific multiclass classifier checkpoints
        multi_modality_pretrained_dir: Directory containing client-specific multiclass modality model checkpoints
        bin_score_model_pretrained_dir: Directory containing client-specific binary score model checkpoints
        bin_score_modality_pretrained_dir: Directory containing client-specific binary score modality model checkpoints
        pretrained_checkpoint_round: Round number to load pretrained models from (e.g., 100)
    """

    temp_path = ""
    for client in client_list:
        temp_path = str(client) +"_" +temp_path
    model_save_path = save_dir + temp_path + "/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)
    
    agg_net_args = argparse.Namespace()
    agg_net_args.epochs = 5
    agg_net_args.batch_size = 128
    agg_net_args.num_classes = 2
    if task == 'binary':
        agg_net_args.task = "binary"
    else:
        agg_net_args.task = "multiclass"
    agg_net_args.learning_rate = 0.0005
    agg_net_args.device = device
    agg_net_args.loss_weight = [1.0, 1.0, 1.0, 1.0, 5.0]
    
    # Build client-specific pretrained model paths
    agg_net_args.bin_pretrained_paths = {}
    agg_net_args.bin_modality_pretrained_paths = {}
    agg_net_args.multi_pretrained_paths = {}
    agg_net_args.multi_modality_pretrained_paths = {}
    agg_net_args.bin_score_model_pretrained_paths = {}
    agg_net_args.bin_score_modality_pretrained_paths = {}
    
    for client in client_list:
        if bin_pretrained_dir:
            # Pattern: dir/20_13_6_4_/_unet_client_4.pth
            agg_net_args.bin_pretrained_paths[str(client)] = os.path.join(
                bin_pretrained_dir, f"_unet_client_{client}.pth"
            )
        
        if bin_modality_pretrained_dir:
            # Pattern: dir/20_13_6_4_/_modality_client_4.pth
            agg_net_args.bin_modality_pretrained_paths[str(client)] = os.path.join(
                bin_modality_pretrained_dir, f"_modality_client_{client}.pth"
            )
        
        if multi_pretrained_dir:
            agg_net_args.multi_pretrained_paths[str(client)] = os.path.join(
                multi_pretrained_dir, f"_unet_client_{client}.pth"
            )
        
        if multi_modality_pretrained_dir:
            agg_net_args.multi_modality_pretrained_paths[str(client)] = os.path.join(
                multi_modality_pretrained_dir, f"_modality_client_{client}.pth"
            )
        
        if bin_score_model_pretrained_dir:
            agg_net_args.bin_score_model_pretrained_paths[str(client)] = os.path.join(
                bin_score_model_pretrained_dir, f"_scoring_client_{client}.pth"
            )
        
        if bin_score_modality_pretrained_dir:
            agg_net_args.bin_score_modality_pretrained_paths[str(client)] = os.path.join(
                bin_score_modality_pretrained_dir, f"_modality_client_{client}.pth"
            )

    # **KEY OPTIMIZATION: Load all pretrained models ONCE at the beginning**
    print("=" * 80)
    print("Loading pretrained models (one-time operation)...")
    print("=" * 80)
    all_pretrained_models = load_pretrained_models(client_list, task, device, agg_net_args)
    print("=" * 80)

    df = pd.read_csv(csv_path)
    train_dataloaders = {}
    val_dataloaders = {}
    test_dataloaders = {}
    num_train_samples_clients = []
    local_dices_before = [[float('-inf')] for _ in range(len(client_list))]
    local_losses_before = [[float('inf')] for _ in range(len(client_list))]
    
    # Load modality config for per-client modalities
    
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
    
    # Create local modality models (one per client, NOT aggregated)
    local_modality_models = {client: SimpleUNet(in_channels=3).to(device) for client in client_list}

    for client in client_list:
        train_df = df[(df['client_id'] == client) & (df['split'] == "train")].reset_index(drop=True)
        num_train_samples_clients.append(len(train_df))
        train_dataset = ImageDataset(train_df, img_size, config, mode='train', client_id=client)
        train_dataloaders[client] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_df = df[(df['client_id'] == client) & (df['split'] == "val")].reset_index(drop=True)
        val_dataset = ImageDataset(val_df, img_size, config, mode='val', client_id=client)
        val_dataloaders[client] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    best_dice = 0.0
    best_loss = float('inf')
    rounds_since_improvement = 0
    start_round = 0
    if checkpoint!= None:
        start_round = checkpoint + 1
        # Load global scoring model from the specified checkpoint round
        checkpoint_path = model_save_path + "_scoring_round_" + str(checkpoint) + "_client_global.pth"
        checkpoint_dict = torch.load(checkpoint_path)
        global_unet.load_state_dict(checkpoint_dict['model_state_dict'])
        start_round = checkpoint_dict['round'] + 1
        best_loss = checkpoint_dict['val_loss']
        local_losses_before = checkpoint_dict['local_best']
        
        # Load local modality models from the specified checkpoint round
        for client in client_list:
            modality_checkpoint_path = model_save_path + "_modality_round_" + str(checkpoint) + "_client_" + str(client) + ".pth"
            if os.path.exists(modality_checkpoint_path):
                modality_checkpoint_dict = torch.load(modality_checkpoint_path)
                local_modality_models[client].load_state_dict(modality_checkpoint_dict['model_state_dict'])
                print(f"Loaded modality model for client {client} from round {checkpoint}")


    rounds_since_improvement = 0
    lrs = [starting_lr for _ in range(len(client_list))]
    
    num_clients_per_round = len(client_list)

    for round in range(start_round, num_rounds):
        
        if round % 5 == 0:
            torch.cuda.empty_cache()

        train_dataloaders_cur_round = [train_dataloaders[i] for i in client_list]
        client_unets = [copy.deepcopy(global_unet) for _ in range(num_clients_per_round)]
        
        for param in global_unet.parameters():
            param.requires_grad = False
        
        global_unet.to(device)

        train_losses_clients = []

        for i in range(num_clients_per_round):
            client_id = client_list[i]
            train_dataloader = train_dataloaders_cur_round[i]
            val_dataloader = val_dataloaders[client_list[i]]
            client_unet = client_unets[i]
            client_modality_model = local_modality_models[client_list[i]]

            print("Round: ", round+1, "Client: ", i+1, f"(Client ID: {client_list[i]})")

            client_unet.to(device)
            client_modality_model.to(device)
            
            # **KEY CHANGE: Pass pre-loaded pretrained models instead of loading them in __init__**
            aggregation_net = AggNet(agg_net_args, model=client_unet, modality_model=client_modality_model, 
                                     train_loader=train_dataloader, val_loader=val_dataloader, 
                                     client_id=client_list[i], 
                                     pretrained_models=all_pretrained_models[client_list[i]])

            t1 = time.time()
            train_loss_per_client = aggregation_net.train(epoch=agg_net_args.epochs)
            t2 = time.time()
            train_losses_clients.append(train_loss_per_client)
            print("Client: ", i+1, "Train Loss: ", train_losses_clients[-1])

            val_loss_client = aggregation_net.val()
            print("Client: ", i+1, "Val Loss: ", val_loss_client)
            if val_loss_client < min(local_losses_before[i]):
                helper_save_model(round, client_id, client_unet, model_save_path + "_scoring", val_loss_client, local_best=None)
                # Save local modality model
                helper_save_model(round, client_id, client_modality_model, model_save_path + "_modality", val_loss_client, local_best=None)

            local_losses_before[i].append(val_loss_client)

        # Perform aggregation
        weights = num_train_samples_clients/np.sum(num_train_samples_clients)
        weights = torch.tensor(weights).to(device)
        global_unet = aggregate(client_unets, weights, device)

        train_loss = np.sum(np.array(train_losses_clients) * weights.cpu().numpy())
    
        # Run validation on the global model
        global_unet.eval()
        val_loss = 0.0

        for client in client_list:
            val_dataloader = val_dataloaders[client]
            # Use the client's local modality model with the global scoring model
            aggregation_net = AggNet(agg_net_args, model=global_unet, modality_model=local_modality_models[client], 
                                     train_loader=None, val_loader=val_dataloader, 
                                     client_id=client,
                                     pretrained_models=all_pretrained_models[client])
            val_loss_client = aggregation_net.val()
            val_loss += val_loss_client

        if len(client_list) > 0:
            val_loss /= len(client_list)
        else:
            val_loss = 0.0
            
        if val_loss < best_loss:
            best_loss = val_loss
            print("New best global model with val loss: ", best_loss)
            rounds_since_improvement = 0
        else:
            rounds_since_improvement +=1
        
        # Save checkpoint every 5 rounds
        if round % 5 == 0:
            # Save global UNet with round number in filename
            save_path = model_save_path + f"_scoring_round_{round}_client_global.pth"
            torch.save({
                'round': round,
                'model_state_dict': global_unet.state_dict(),
                'val_loss': val_loss,
                'local_best': local_losses_before
            }, save_path)
            print(f"Saved global UNet checkpoint at round {round}: {save_path}")
            
            # Save local modality models for each client
            for client in client_list:
                modality_save_path = model_save_path + f"_modality_round_{round}_client_{client}.pth"
                torch.save({
                    'round': round,
                    'model_state_dict': local_modality_models[client].state_dict(),
                    'val_loss': val_loss,
                }, modality_save_path)
                print(f"Saved modality model for client {client} at round {round}")
            
            # Optionally remove old checkpoint from 5 rounds ago to save space
            if round >= 10:
                old_round = round - 10
                old_unet_path = model_save_path + f"_scoring_round_{old_round}_client_global.pth"
                if os.path.exists(old_unet_path):
                    os.remove(old_unet_path)
                    print(f"Removed old UNet checkpoint from round {old_round}")
                
                for client in client_list:
                    old_modality_path = model_save_path + f"_modality_round_{old_round}_client_{client}.pth"
                    if os.path.exists(old_modality_path):
                        os.remove(old_modality_path)
                        print(f"Removed old modality checkpoint for client {client} from round {old_round}")


        print("Round: ", round+1, "Train Loss: ", train_loss, "Val Loss: ", val_loss)

        if rounds_since_improvement >= patience:
            print("Early stopping at round: ", round+1)
            break
    return global_model


if(__name__ =="__main__"):
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default="FedAvg", help='Federated learning method')
    parser.add_argument('--csv_path', type=str, default="/home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv", help='Path to the CSV file')
    parser.add_argument('--clients', type=str, default="[1,2,3,4,5]", help='List of client IDs')
    parser.add_argument('--num_rounds', type=int, default=200, help='Number of communication rounds')
    parser.add_argument('--img_size', type=str, default="[224]", help='Image size')
    parser.add_argument('--checkpoint', type=int, default=None, help='Path to checkpoint')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--temperature', type=float, default=0.07, help='Temperature for contrastive loss')
    parser.add_argument('--patience', type=int, default=20, help='Patience for early stopping')
    parser.add_argument('--starting_lr', type=float, default=1e-3, help='Starting learning rate for optimizers')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id to use')
    parser.add_argument('--task', type=str, default='binary', help='Task type: binary or multiclass')
    parser.add_argument('--save_dir', type=str, default="/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_multi/", help='Directory to save model weights')
    
    # Pretrained model directories (client-specific models will be loaded from these)
    parser.add_argument('--bin_pretrained_dir', type=str, default=None, help='Directory with binary classifier checkpoints')
    parser.add_argument('--bin_modality_pretrained_dir', type=str, default=None, help='Directory with binary modality model checkpoints')
    parser.add_argument('--multi_pretrained_dir', type=str, default=None, help='Directory with multiclass classifier checkpoints')
    parser.add_argument('--multi_modality_pretrained_dir', type=str, default=None, help='Directory with multiclass modality model checkpoints')
    parser.add_argument('--bin_score_model_pretrained_dir', type=str, default=None, help='Directory with binary score model checkpoints')
    parser.add_argument('--bin_score_modality_pretrained_dir', type=str, default=None, help='Directory with binary score modality model checkpoints')
    parser.add_argument('--pretrained_checkpoint_round', type=int, default=100, help='Round number to load pretrained models from')
    
    parser.add_argument('--modality', type=str, default="['t1', 't1ce', 't2', 'flair']", help='List of modalities to use')
    
    args = parser.parse_args()
    method = args.method
    csv_path = args.csv_path    
    client_list = ast.literal_eval(args.clients)
    num_rounds = args.num_rounds
    img_size = ast.literal_eval(args.img_size)
    checkpoint = args.checkpoint
    batch_size = args.batch_size
    num_workers = args.num_workers
    temperature = args.temperature
    patience = args.patience
    starting_lr = args.starting_lr
    device = "cuda:" + str(args.gpu) if torch.cuda.is_available() else "cpu"
    print("Using device: ", device)
    global_model = None
    model = None
    train(method=method, model=model, csv_path=csv_path, client_list=client_list, num_rounds=num_rounds, 
          global_model=global_model, device=device, img_size=img_size, checkpoint=checkpoint, 
          batch_size=batch_size, num_workers=num_workers, temperature=temperature, patience=patience, 
          starting_lr=starting_lr, task=args.task, save_dir=args.save_dir, 
          bin_pretrained_dir=args.bin_pretrained_dir,
          bin_modality_pretrained_dir=args.bin_modality_pretrained_dir,
          multi_pretrained_dir=args.multi_pretrained_dir,
          multi_modality_pretrained_dir=args.multi_modality_pretrained_dir,
          bin_score_model_pretrained_dir=args.bin_score_model_pretrained_dir,
          bin_score_modality_pretrained_dir=args.bin_score_modality_pretrained_dir,
          pretrained_checkpoint_round=args.pretrained_checkpoint_round,
          modality=args.modality)
