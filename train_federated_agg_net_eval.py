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
from dataset_personalized import InferenceDataset
from models import *
from loss import *
from evaluation import *
from utils import * 
from sklearn.metrics import roc_auc_score, confusion_matrix




torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True


class Design_CAM(object):

    def __init__(self, args, client_id): 

        # self.project_path = args.project_path
        # self.record_path = args.record_path
        self.task = args.task  # 'binary' or 'multiclass'
        self.device = args.device
        self.client_id = client_id
        
        # Load client-specific models (UNet + Modality)
        multi_model = Res18_Classifier(num_classes=2)
        binary_model = Res18_Classifier(num_classes=1)
        bin_score_model = Res_Scoring().to(self.device)
        multi_score_model = Res_Scoring().to(self.device)
        
        # Load client-specific binary modality model
        binary_modality_model = SimpleUNet(in_channels=3)
        # Load client-specific multiclass modality model
        multi_modality_model = SimpleUNet(in_channels=3)
        # Load client-specific binary score modality model
        bin_score_modality_model = SimpleUNet(in_channels=3)
        # Load client-specific multiclass score modality model
        multi_score_modality_model = SimpleUNet(in_channels=3)
        
        # Load client-specific pretrained models
        if str(client_id) in args.bin_pretrained_paths:
            binary_model.load_pretrain_weight(args.bin_pretrained_paths[str(client_id)])
            print(f"Loaded binary UNet for client {client_id}")
        else:
            raise Exception(f"No pretrained binary UNet found for client {client_id}")
            
        if str(client_id) in args.multi_pretrained_paths:
            multi_model.load_pretrain_weight(args.multi_pretrained_paths[str(client_id)])
            print(f"Loaded multiclass UNet for client {client_id}")
        else:
            raise Exception(f"No pretrained multiclass UNet found for client {client_id}")
        
        if str(client_id) in args.bin_modality_pretrained_paths:
            checkpoint = torch.load(args.bin_modality_pretrained_paths[str(client_id)], map_location=self.device)
            binary_modality_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded binary modality model for client {client_id}")
        else:
            raise Exception(f"No pretrained binary modality model found for client {client_id}")
            
        if str(client_id) in args.multi_modality_pretrained_paths:
            checkpoint = torch.load(args.multi_modality_pretrained_paths[str(client_id)], map_location=self.device)
            multi_modality_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded multiclass modality model for client {client_id}")
        else:
            raise Exception(f"No pretrained multiclass modality model found for client {client_id}")
        
        # Load binary score modality model
        if hasattr(args, 'bin_score_modality_pretrained_paths') and str(client_id) in args.bin_score_modality_pretrained_paths:
            checkpoint = torch.load(args.bin_score_modality_pretrained_paths[str(client_id)], map_location=self.device)
            bin_score_modality_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded binary score modality model for client {client_id}")
        else:
            print(f"Warning: No pretrained binary score modality model found for client {client_id}, using binary modality model instead")
            bin_score_modality_model = binary_modality_model  # Fallback
        
        # Load multiclass score modality model
        if hasattr(args, 'multi_score_modality_pretrained_paths') and str(client_id) in args.multi_score_modality_pretrained_paths:
            checkpoint = torch.load(args.multi_score_modality_pretrained_paths[str(client_id)], map_location=self.device)
            multi_score_modality_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded multiclass score modality model for client {client_id}")
        else:
            print(f"Warning: No pretrained multiclass score modality model found for client {client_id}, using multiclass modality model instead")
            multi_score_modality_model = multi_modality_model  # Fallback
        
        # Load scoring models (if available, otherwise optional)
        if hasattr(args, 'bin_score_model_pretrained_paths') and str(client_id) in args.bin_score_model_pretrained_paths:
            bin_score_model.load_pretrain_weight(args.bin_score_model_pretrained_paths[str(client_id)])
            print(f"Loaded binary scoring model for client {client_id}")
        elif hasattr(args, 'bin_score_model_pretrained_path'):
            # Fallback to global scoring model if available
            bin_score_model.load_pretrain_weight(args.bin_score_model_pretrained_path)
            print(f"Loaded global binary scoring model")
            
        if hasattr(args, 'multi_score_model_pretrained_paths') and str(client_id) in args.multi_score_model_pretrained_paths:
            multi_score_model.load_pretrain_weight(args.multi_score_model_pretrained_paths[str(client_id)])
            print(f"Loaded multiclass scoring model for client {client_id}")
        elif hasattr(args, 'multi_score_model_pretrained_path'):
            # Fallback to global scoring model if available
            multi_score_model.load_pretrain_weight(args.multi_score_model_pretrained_path)
            print(f"Loaded global multiclass scoring model")

        # Freeze all models
        for param in binary_model.parameters():
            param.requires_grad = False
        for param in multi_model.parameters():
            param.requires_grad = False
        for param in binary_modality_model.parameters():
            param.requires_grad = False
        for param in multi_modality_model.parameters():
            param.requires_grad = False
        for param in bin_score_model.parameters():
            param.requires_grad = False
        for param in multi_score_model.parameters():
            param.requires_grad = False
        for param in bin_score_modality_model.parameters():
            param.requires_grad = False
        for param in multi_score_modality_model.parameters():
            param.requires_grad = False

        self.binary_model = binary_model.to(self.device).eval()
        self.multi_model = multi_model.to(self.device).eval()
        self.binary_modality_model = binary_modality_model.to(self.device).eval()
        self.multi_modality_model = multi_modality_model.to(self.device).eval()
        self.bin_score_model = bin_score_model.to(self.device).eval()
        self.multi_score_model = multi_score_model.to(self.device).eval()
        self.bin_score_modality_model = bin_score_modality_model.to(self.device).eval()
        self.multi_score_modality_model = multi_score_modality_model.to(self.device).eval()

        # Define save directory
        self.save_dir = f'/home/tarun/weakly_federated/results/exp_5/stat_proto_exp4_basic/client_{client_id}/'
        os.makedirs(self.save_dir, exist_ok=True)
    
    def step(self, img):

        img = img.to(self.device)

        # --- Pass through client-specific modality models first ---
        binary_modality_features = self.binary_modality_model(img)
        multi_modality_features = self.multi_modality_model(img)

        # --- Binary and Multi CAM extraction (using modality features) ---
        logits_collect_binary, map_collect_binary = self.binary_model(binary_modality_features)
        logits_collect_multi, map_collect_multi = self.multi_model(multi_modality_features)
        
        # --- Binary ame map computation (using bin_score_modality_model) ---
        bin_score_modality_features = self.bin_score_modality_model(img)
        map_collect_binary_copy = [t.clone() for t in map_collect_binary]
        _, _, _, bin_ame_map = self.bin_score_model(bin_score_modality_features, map_collect_binary_copy)
        bin_ame_map = self.normalize_map(bin_ame_map)

        # --- binary guidance ---
        map_collect_multi = torch.stack(map_collect_multi, dim=0)
        map_collect = bin_ame_map * map_collect_multi

        # --- Unbind (convert to list of tensors) ---
        map_collect = list(map_collect.unbind(0))
        
        # --- Multi-class score model (using multi_score_modality_model) ---
        multi_score_modality_features = self.multi_score_modality_model(img)
        _, _, _, ame_map = self.multi_score_model(multi_score_modality_features, map_collect)

        # --- Final attention maps ---
        ame_map = torch.cat((ame_map, bin_ame_map), dim=1)
        
        return ame_map.detach().cpu(), logits_collect_binary[-1].detach().cpu(), logits_collect_multi[-1].detach().cpu()
    
    def normalize_map(self, att_map: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        n, c, h, w = att_map.size()
        flat = att_map.view(n, c, -1)
        min_val = flat.min(2, keepdim=True)[0]
        max_val = flat.max(2, keepdim=True)[0]
        normalized = (flat - min_val) / (max_val - min_val + eps)
        return normalized.view(n, c, h, w)


    def postprocess_cam(self, cam, binary_cam, thresholds=None):

        cam = np.maximum(cam, 0)
        cam = cam / cam.max()
        binary_cam = np.maximum(binary_cam, 0)
        binary_cam = binary_cam / binary_cam.max()

        cam =np.where(binary_cam>thresholds, cam*binary_cam, 0)
        cam = np.where(cam>0.4, 1, 0)

        return cam

    def run_tumor_test(self, loader, threshold=None):
        self.binary_model.eval()
        self.multi_model.eval()
        self.bin_score_model.eval()
        self.multi_score_model.eval()
        
        log_path = os.path.join(self.save_dir, "results.log")
        log_file = open(log_path, "w+")
        log_file.writelines(str(datetime.now())+"\n")
        log_file.close()
        csv_path = os.path.join(self.save_dir, "tumor_result.csv")
        csv_file = open(csv_path, "w+")
        csv_file.writelines("Img Name, Core Dice, Core IoU, Core HD95, Edema Dice, Edema IoU, Edema HD95\n")
        csv_file.close()

        test_bar = tqdm(loader)

        result_metric = {
            'Core Dice': [],
            'Core IoU': [],
            'Core HD95': [],
            'Edema Dice': [],
            'Edema IoU': [],
            'Edema HD95': []
        }

        with torch.no_grad():
            for img_name, case_batch, seg_batch in test_bar:
                img_name = img_name[0][:-4]

                ame_map, binary_logit, class_logit = self.step(case_batch)

                binary_logit = binary_logit.squeeze(0).cpu().numpy()
                class_logit = class_logit.squeeze(0).cpu().numpy()

                logit = np.concatenate((class_logit, binary_logit), axis=0)
                input_image = case_batch[0].permute(1, 2, 0)
                ame_map = self.CAM_algo(input_image, ame_map, img_name)

                results={}

                for i, class_name in enumerate(['core', 'edema']):
                    if class_name == 'core':
                        gt = np.where(seg_batch[0][0].numpy()!=0, 1, 0) + np.where(seg_batch[0][1].numpy()!=0, 1, 0)
                    elif class_name == 'edema':
                        gt = np.where(seg_batch[0][2].numpy()!=0, 1, 0)
                    else:
                        raise ValueError(f"Unknown class name: {class_name}")
                    
                    final_seg = self.postprocess_cam(ame_map[i], ame_map[-1], threshold)
                    
                    #using predicted logit to determine no tumor or tumor
                    if logit[i] < 0.5:
                        final_seg = np.zeros_like(gt)
                    result = compute_seg_metrics(gt, final_seg)
                    results[class_name] = result

                csv_file = open(csv_path, "a")
                csv_file.writelines(f"{img_name}, {results['core']['Dice']:.3f}, {results['core']['IoU']:.3f}, {results['core']['HD95']:.3f}, {results['edema']['Dice']:.3f}, {results['edema']['IoU']:.3f}, {results['edema']['HD95']:.3f}\n")
                csv_file.close()

                for k, v in results.items():
                    result_metric[f"{k.capitalize()} Dice"].append(v['Dice'])
                    result_metric[f"{k.capitalize()} IoU"].append(v['IoU'])
                    result_metric[f"{k.capitalize()} HD95"].append(v['HD95'])

        for k, v in result_metric.items():
            result_metric[k] = np.mean(v)
        test_bar.close()

        log_file = open(log_path, "a")
        log_file.writelines("Average Results\n")
        for k, v in result_metric.items():
            log_file.writelines(f"{k}: {v:.3f}\n")
        log_file.close()

        return result_metric

    def CAM_algo(self, input_image, ame_map, img_name, output_hist=False):
        
        for i in range(ame_map.shape[1]):
            if (ame_map[0][i].max() - ame_map[0][i].min()) > 0:
                ame_map[0][i] = (ame_map[0][i] - ame_map[0][i].min()) / (ame_map[0][i].max() - ame_map[0][i].min()+1e-5)

        ame_map = ame_map.squeeze(0).numpy()
        ame_map  = (1-ame_map)
        return ame_map


def evaluation(method="FedAvg", model=None, csv_path=None, client_list=None, num_rounds=200, global_model=None, device=0, img_size=None, checkpoint=None, batch_size=8, num_workers=4, temperature=0.07, patience=20, starting_lr=1e-3, task='binary',
               bin_pretrained_dir=None, bin_modality_pretrained_dir=None,
               multi_pretrained_dir=None, multi_modality_pretrained_dir=None,
               bin_score_pretrained_dir=None, multi_score_pretrained_dir=None,
               bin_score_modality_pretrained_dir=None, multi_score_modality_pretrained_dir=None):

    temp_path = ""
    for client in client_list:
        temp_path = str(client) +"_" +temp_path
    
    # Setup arguments for Design_CAM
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
    agg_net_args.multi_score_model_pretrained_paths = {}
    agg_net_args.bin_score_modality_pretrained_paths = {}
    agg_net_args.multi_score_modality_pretrained_paths = {}
    
    for client in client_list:
        if bin_pretrained_dir:
            agg_net_args.bin_pretrained_paths[str(client)] = os.path.join(
                bin_pretrained_dir, f"_personalized_unet_client_{client}.pth"
            )
        
        if bin_modality_pretrained_dir:
            agg_net_args.bin_modality_pretrained_paths[str(client)] = os.path.join(
                bin_modality_pretrained_dir, f"_personalized_modality_client_{client}.pth"
            )
        
        if multi_pretrained_dir:
            agg_net_args.multi_pretrained_paths[str(client)] = os.path.join(
                multi_pretrained_dir, f"_personalized_unet_client_{client}.pth"
            )
        
        if multi_modality_pretrained_dir:
            agg_net_args.multi_modality_pretrained_paths[str(client)] = os.path.join(
                multi_modality_pretrained_dir, f"_personalized_modality_client_{client}.pth"
            )
        
        if bin_score_pretrained_dir:
            agg_net_args.bin_score_model_pretrained_paths[str(client)] = os.path.join(
                bin_score_pretrained_dir, f"_personalized_scoring_client_{client}.pth"
            )
        
        if multi_score_pretrained_dir:
            agg_net_args.multi_score_model_pretrained_paths[str(client)] = os.path.join(
                multi_score_pretrained_dir, f"_personalized_scoring_client_{client}.pth"
            )
        
        if bin_score_modality_pretrained_dir:
            agg_net_args.bin_score_modality_pretrained_paths[str(client)] = os.path.join(
                bin_score_modality_pretrained_dir, f"_personalized_modality_client_{client}.pth"
            )
        
        if multi_score_modality_pretrained_dir:
            agg_net_args.multi_score_modality_pretrained_paths[str(client)] = os.path.join(
                multi_score_modality_pretrained_dir, f"_personalized_modality_client_{client}.pth"
            )

    df = pd.read_csv(csv_path)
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

    all_results = {}
    for client in client_list:
        print(f"\n{'='*60}")
        print(f"Evaluating Client {client}")
        print(f"{'='*60}")
        
        # Get test data for this specific client
        test_df = df[(df['split'] == "test") & (df['client_id'] == client)].reset_index(drop=True)
        if len(test_df) == 0:
            print(f"Warning: No test data found for client {client}")
            continue
            
        test_dataset = InferenceDataset(test_df, img_size, config, client_id=client)
        test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True)
        
        # Create Design_CAM with client-specific models
        des_cam = Design_CAM(agg_net_args, client_id=client)
        result_metrics = des_cam.run_tumor_test(test_dataloader, threshold=0.5)
        all_results[client] = result_metrics
        
        print(f"\nClient {client} Results:")
        for k, v in result_metrics.items():
            print(f"  {k}: {v:.3f}")
    
    # Compute and print average results across all clients
    if all_results:
        print(f"\n{'='*60}")
        print("Average Results Across All Clients")
        print(f"{'='*60}")
        avg_results = {}
        for metric in list(all_results.values())[0].keys():
            avg_results[metric] = np.mean([result[metric] for result in all_results.values()])
            print(f"{metric}: {avg_results[metric]:.3f}")
    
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
    
    # Directories for client-specific pretrained models
    parser.add_argument('--bin_pretrained_dir', type=str, default=None, help='Directory containing client-specific binary UNet models')
    parser.add_argument('--bin_modality_pretrained_dir', type=str, default=None, help='Directory containing client-specific binary modality models')
    parser.add_argument('--multi_pretrained_dir', type=str, default=None, help='Directory containing client-specific multiclass UNet models')
    parser.add_argument('--multi_modality_pretrained_dir', type=str, default=None, help='Directory containing client-specific multiclass modality models')
    parser.add_argument('--bin_score_pretrained_dir', type=str, default=None, help='Directory containing client-specific binary scoring models')
    parser.add_argument('--multi_score_pretrained_dir', type=str, default=None, help='Directory containing client-specific multiclass scoring models')
    parser.add_argument('--bin_score_modality_pretrained_dir', type=str, default=None, help='Directory containing client-specific binary score modality models')
    parser.add_argument('--multi_score_modality_pretrained_dir', type=str, default=None, help='Directory containing client-specific multiclass score modality models')
    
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
    evaluation(method=method, model=model, csv_path=csv_path, client_list=client_list, 
               num_rounds=num_rounds, global_model=global_model, device=device, img_size=img_size, 
               checkpoint=checkpoint, batch_size=batch_size, num_workers=num_workers, 
               temperature=temperature, patience=patience, starting_lr=starting_lr, task=args.task,
               bin_pretrained_dir=args.bin_pretrained_dir,
               bin_modality_pretrained_dir=args.bin_modality_pretrained_dir,
               multi_pretrained_dir=args.multi_pretrained_dir,
               multi_modality_pretrained_dir=args.multi_modality_pretrained_dir,
               bin_score_pretrained_dir=args.bin_score_pretrained_dir,
               multi_score_pretrained_dir=args.multi_score_pretrained_dir,
               bin_score_modality_pretrained_dir=args.bin_score_modality_pretrained_dir,
               multi_score_modality_pretrained_dir=args.multi_score_modality_pretrained_dir)
