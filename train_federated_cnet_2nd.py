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
from models import Res18_Classifier, SimpleUNet
from loss import *
from sklearn.metrics import roc_auc_score, confusion_matrix
import json




torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True


def helper_train(unet_model, modality_model, train_loader, unet_optimizer, modality_optimizer, criterion, device, method="FedAvg", batch_size=128):
    for epoch in range(5):
        unet_model.train()
        modality_model.train()
        train_bar = train_loader
        total_loss, total_num = 0.0, 0
        train_labels, pred_results = [], []
        for case_batch, label_batch in train_bar:
            case_batch = case_batch.to(device)
            label_batch = label_batch.to(device)
            
            # Zero gradients for both optimizers
            unet_optimizer.zero_grad()
            modality_optimizer.zero_grad()
            
            loss, pred_batch, loss_collect = step(unet_model, modality_model, case_batch, label_batch, criterion=criterion, device=device)
            
            # Backward pass (gradients flow through both models)
            loss.backward()
            
            # Update both models
            unet_optimizer.step()
            modality_optimizer.step()

            total_num += case_batch.size(0)
            total_loss += loss.item() * case_batch.size(0)
            # train_bar.set_description(f'Train Epoch: [{epoch}/{self.epochs}] Loss: {total_loss / total_num:.4f}')

            pred_results.append(pred_batch)
            train_labels.append(label_batch.detach().cpu())
        pred_results = torch.cat(pred_results, dim=0).numpy()
        train_labels = torch.cat(train_labels, dim=0).numpy()
        # acc, hard_accuracy, sensitivity, specificity, auc_score = evaluate(train_labels, pred_results)
    return total_loss / total_num

def step(unet_model, modality_model, data_batch, label_batch, no_cl=False, criterion=None, device="cpu"):
        # First pass through local modality model
        modality_features = modality_model(data_batch.to(device))
        
        # Then pass modality features to UNet
        logits_collect, _,=  unet_model(modality_features)
        loss = 0
        ic_weight = [0.25, 0.5, 0.75, 1.0]
        loss_collect = []

        for idx, logits in enumerate(logits_collect):
            loss_val = criterion(logits, label_batch.to(device).float())
            loss_collect.append(loss_val.detach().cpu())
            loss += ic_weight[idx] * loss_val

        pred = torch.sigmoid(logits_collect[-1])
        return loss, pred.detach().cpu(), loss_collect
def evaluate(labels, pred):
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
    # specificity = tn / (tn + fp + 1e-7)
    # sensitivity = tp / (tp + fn + 1e-7)
    # hard_accuracy = multilabel_hard_accuracy(labels, out_results)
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


def multilabel_hard_accuracy(y_true, y_pred):
    y_pred = np.array(y_pred)
    y_true = np.array(y_true)
    correct = sum(np.array_equal(y_true[i], y_pred[i]) for i in range(y_true.shape[0]))
    return correct / y_true.shape[0]

def helper_validate(unet_model, modality_model, val_loader, device, criterion, batch_size=128):
    unet_model.eval()
    modality_model.eval()
    val_bar = val_loader
    total_loss, total_num = 0.0, 0
    val_labels, pred_results = [], []

    with torch.no_grad():
        for case_batch, label_batch in val_bar:
            loss, pred_batch, _ = step(unet_model, modality_model, case_batch, label_batch, device=device, criterion=criterion)
            total_num += case_batch.size(0)
            total_loss += loss.item() * case_batch.size(0)
            # val_bar.set_description(f'Val Epoch: [{epoch}/{self.epochs}] Loss: {total_loss / total_num:.4f}')
            pred_results.append(pred_batch)
            val_labels.append(label_batch.detach().cpu())

    pred_results = torch.cat(pred_results, dim=0).numpy()
    val_labels = torch.cat(val_labels, dim=0).numpy()
    acc = evaluate(val_labels, pred_results)
    return acc

# def helper_save_model(round, client, model, path, val_acc, local_best=None, model_type='unet'):
#     """
#     Save model checkpoint with round number in filename.
#     model_type: 'unet' for global UNet model, 'modality' for local modality model
#     """
#     if model_type == 'unet':
#         save_path = path + "_unet_round_" + str(round) + "_client_" + str(client)+ ".pth"
#     else:  # modality model
#         save_path = path + "_modality_round_" + str(round) + "_client_" + str(client)+ ".pth"
    
#     torch.save({
#         'round': round,
#         'model_state_dict': model.state_dict(),
#         'val_acc': val_acc,
#         'local_best': local_best
#     }, save_path)
#     print("Model saved at: ", save_path)

# def helper_remove_model(path, round, client, model_type='unet'):
#     """
#     Remove old checkpoint.
#     model_type: 'unet' for global UNet model, 'modality' for local modality model
#     """
#     if model_type == 'unet':
#         remove_path = path + "_unet_round_" + str(round) + "_client_" + str(client)+ ".pth"
#     else:  # modality model
#         remove_path = path + "_modality_round_" + str(round) + "_client_" + str(client)+ ".pth"
    
#     if os.path.exists(remove_path):
#         os.remove(remove_path)
#         print("Removed old model at: ", remove_path)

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

def train(method="FedAvg", model=None, csv_path=None, client_list=None, num_rounds=200, global_model=None, device=0, img_size=None, checkpoint=None, batch_size=8, num_workers=4, temperature=0.07, patience=20, starting_lr=1e-3, save_dir = None, modality = None):

    temp_path = ""
    for client in client_list:
        temp_path = str(client) +"_" +temp_path
    model_save_path = save_dir + temp_path + "/"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)
    df = pd.read_csv(csv_path)
    criterion = MultiLabelFocalLoss().to(device)
    #get the models:
    
    # global_unet.load_pretrain_weight("/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_clnet/21_20_13_6_4_/_model_client_global_best.pth")
    #get the dataloaders for the clients
    train_dataloaders = {}
    val_dataloaders = {}
    test_dataloaders = {}
    num_train_samples_clients = []
    local_dices_before = [[float('-inf')] for _ in range(len(client_list))]
    local_losses_before = [[float('inf')] for _ in range(len(client_list))]
    # Load modality config for per-client modalities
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
    
    global_unet = Res18_Classifier(num_classes=len(config['combine'])).to(device)
    
    # Create local modality models (one per client, NOT aggregated)
    local_modality_models = {client: SimpleUNet(in_channels=3).to(device) for client in client_list}
    
    print(len(config['combine']))
    for client in client_list:
        train_df = df[(df['client_id'] == client) & (df['split'] == "train")].reset_index(drop=True)
        num_train_samples_clients.append(len(train_df))
        train_dataset = ImageDataset(train_df, img_size, config, mode='train', client_id=client)
        train_dataloaders[client] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_df = df[(df['client_id'] == client) & (df['split'] == "val")].reset_index(drop=True)
        val_dataset = ImageDataset(val_df, img_size, config, mode='val', client_id=client)
        val_dataloaders[client] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        # test_df = df[(df['client_id'] == client) & (df['split'] == "test")].reset_index(drop=True)
        # test_dataset = ImageDataset(test_df, img_size, config, mode='test')
        # test_dataloaders[client] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    best_dice = 0.0
    best_loss = float('inf')
    rounds_since_improvement = 0
    start_round = 0
    if checkpoint!= None:
        start_round = checkpoint + 1
        # Load global UNet from the specified checkpoint round
        checkpoint_path = model_save_path + "_unet_round_" + str(checkpoint) + "_client_global.pth"
        checkpoint_dict = torch.load(checkpoint_path)
        global_unet.load_state_dict(checkpoint_dict['model_state_dict'])
        start_round = checkpoint_dict['round'] + 1
        best_dice = checkpoint_dict['val_acc']
        local_dices_before = checkpoint_dict['local_best']
        
        # Load local modality models from the specified checkpoint round
        for client in client_list:
            modality_checkpoint_path = model_save_path + "_modality_round_" + str(checkpoint) + "_client_" + str(client) + ".pth"
            if os.path.exists(modality_checkpoint_path):
                modality_checkpoint_dict = torch.load(modality_checkpoint_path)
                local_modality_models[client].load_state_dict(modality_checkpoint_dict['model_state_dict'])
                print(f"Loaded modality model for client {client} from round {checkpoint}")
            else:
                print(f"No modality checkpoint found for client {client} at round {checkpoint}, initializing new model.")
                return 0


    rounds_since_improvement = 0
    #learning_rate = lrs_scheduled[start_round]
    lrs = [starting_lr for _ in range(len(client_list))]
    

    #####
    num_clients_per_round = len(client_list) #select all the clients in every round
    #summary = get_summary(global_model, datadict_train=datadict_train, device=device, buckets=buckets)

    for round in range(start_round, num_rounds):
        
        #select the clients. Here, we have only 5 clients. So, we select all of them
        #every 5th round, sync the vram
        if round % 5 == 0:
            torch.cuda.empty_cache()


        train_dataloaders_cur_round = [train_dataloaders[i] for i in client_list]
        client_unets = [copy.deepcopy(global_unet) for _ in range(num_clients_per_round)]
        
        # Create separate optimizers for UNet and modality models
        client_unet_optimizers = [optim.Adam(list(client_unets[i].parameters()), lr=lrs[i], weight_decay=1e-5) for i in range(num_clients_per_round)]
        client_modality_optimizers = [optim.Adam(list(local_modality_models[client_list[i]].parameters()), lr=lrs[i], weight_decay=1e-5) for i in range(num_clients_per_round)]
        
        #freeze the global unet and segmenter
        for param in global_unet.parameters():
            param.requires_grad = False
        
        
        global_unet.to(device)


        train_losses_clients = []

        for i in range(num_clients_per_round):
            train_dataloader = train_dataloaders_cur_round[i]
            client_id = client_list[i]
            val_dataloader = val_dataloaders[client_list[i]]
            client_unet = client_unets[i]
            client_unet_optimizer = client_unet_optimizers[i]
            client_modality_model = local_modality_models[client_list[i]]
            client_modality_optimizer = client_modality_optimizers[i]
                    
            #client_scheduler = client_schedulers[i]

            print("Round: ", round+1, "Client: ", i+1)

            #move the models to the device
            client_unet.to(device)
            client_modality_model.to(device)

            #add all the hooks and zero out the layers
            t1 = time.time()
            train_loss_per_client = helper_train(client_unet, client_modality_model, train_dataloader, client_unet_optimizer, client_modality_optimizer, criterion, device, batch_size=batch_size)
            t2 = time.time()
            train_losses_clients.append(train_loss_per_client)
            print("Client: ", i+1, "Train Loss: ", train_losses_clients[-1])

            #validate the local model on its validation data
            # validate the local model on its validation data
            val_acc_client = helper_validate(client_unet, client_modality_model, val_dataloader, device, criterion, batch_size=batch_size)
            print("Client: ", i+1, "Val Acc: ", val_acc_client)
            if val_acc_client > max(local_dices_before[i]):
                # Save UNet
                helper_save_model(round, client_id, client_unet, model_save_path + "_unet", val_acc_client, local_best=None)
                # Save local modality model
                helper_save_model(round, client_id, client_modality_model, model_save_path + "_modality", val_acc_client, local_best=None)

            local_dices_before[i].append(val_acc_client)

        #perform aggregation
        weights = num_train_samples_clients/np.sum(num_train_samples_clients)
        weights = torch.tensor(weights).to(device)
        global_unet = aggregate(client_unets, weights, device)

        #global_model = aggregate(client_models, weights, device)

        #perform weighted average of the train dice and train loss in train_losses_clients and train_dices_clients
        train_loss = np.sum(np.array(train_losses_clients) * weights.cpu().numpy())
    

        #run validation on the global model. All the clients participate in the validation process.
        global_unet.eval()

        #(maybe try weighted average for validation as well). Here, we do a simple average.
        val_loss = 0.0
        val_dice = 0.0

        # correctly initialize accumulator before averaging across clients
        val_acc = 0.0
        for client in client_list:
            val_dataloader = val_dataloaders[client]
            # Use the client's local modality model with the global UNet
            val_acc_client = helper_validate(global_unet, local_modality_models[client], val_dataloader, device, criterion, batch_size=batch_size)
            val_acc += val_acc_client

        # avoid division by zero if client_list is empty
        if len(client_list) > 0:
            val_acc /= len(client_list)
        else:
            val_acc = 0.0
        if val_acc > best_dice:
            best_dice = val_acc
            print("New best global model with val dice: ", best_dice)
            rounds_since_improvement = 0
        else:
            rounds_since_improvement +=1
        
        # Save checkpoint every 5 rounds
        if round % 5 == 0:
            # Save global UNet with round number in filename
            save_path = model_save_path + f"_unet_round_{round}_client_global.pth"
            torch.save({
                'round': round,
                'model_state_dict': global_unet.state_dict(),
                'val_acc': val_acc,
                'local_best': local_dices_before
            }, save_path)
            print(f"Saved global UNet checkpoint at round {round}: {save_path}")
            
            # Save local modality models for each client
            for client in client_list:
                modality_save_path = model_save_path + f"_modality_round_{round}_client_{client}.pth"
                torch.save({
                    'round': round,
                    'model_state_dict': local_modality_models[client].state_dict(),
                    'val_acc': val_acc,
                }, modality_save_path)
                print(f"Saved modality model for client {client} at round {round}")
            
            # Optionally remove old checkpoint from 5 rounds ago to save space
            if round >= 10:
                old_round = round - 10
                old_unet_path = model_save_path + f"_unet_round_{old_round}_client_global.pth"
                if os.path.exists(old_unet_path):
                    os.remove(old_unet_path)
                    print(f"Removed old UNet checkpoint from round {old_round}")
                
                for client in client_list:
                    old_modality_path = model_save_path + f"_modality_round_{old_round}_client_{client}.pth"
                    if os.path.exists(old_modality_path):
                        os.remove(old_modality_path)
                        print(f"Removed old modality checkpoint for client {client} from round {old_round}")

    
        #print("Round: ", round+1, "Train Loss: ", train_loss, "Train Dice: ", train_dice, "Val Loss: ", val_loss, "Val Dice: ", val_dice)
        print("Round: ", round+1, "Train Loss: ", train_loss, "Val Loss: ", val_loss)

        #np.save(result_save_path + '_loss' + '.npy', [train_losses_all, val_losses_all, train_dices, val_dices_all])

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
    parser.add_argument('--save_dir', type=str, default="/home/Tarun/weak_fed/vivek_code/model_weights/fedavg/vivek_cnet_2nd/", help='Directory to save models')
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
    train(method=method, model=model, csv_path=csv_path, client_list=client_list, num_rounds=num_rounds, global_model=global_model, device=device, img_size=img_size, checkpoint=checkpoint, batch_size=batch_size, num_workers=num_workers, temperature=temperature, patience=patience, starting_lr=starting_lr, save_dir=args.save_dir, modality= args.modality)
