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
from dataset import TrainDataset
from models import Res18
from loss import *




torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True


def helper_train(model, train_loader, optimizer, criterion, device, method="FedAvg", batch_size=128):
    for epoch in range(5):
        model.train()
        train_bar = train_loader
        total_loss, total_num = 0.0, 0
        for aug1, aug2, label in train_bar:
            optimizer.zero_grad()
            loss = step(model, aug1, aug2, label, criterion, device)
            loss.backward()
            optimizer.step()

            total_num += batch_size
            total_loss += loss.item() * batch_size
            average_loss = total_loss / total_num

    return total_loss / total_num

def step(model, aug1, aug2, label, criterion, device):
        aug1 = aug1.to(device)
        aug2 = aug2.to(device)
        label = label.to(device).float()
        _, out1 = model(aug1)
        _, out2 = model(aug2)
        return criterion(out1, out2,label)

def helper_validate(model, val_loader, device, criterion, batch_size=128):
    model.eval()
    val_bar = val_loader
    total_loss, total_num = 0.0, 0
    with torch.no_grad():
        for aug1, aug2, label in val_bar:
            loss = step(model, aug1, aug2, label, criterion, device)
            total_num += batch_size
            total_loss += loss.item() * batch_size
            average_loss = total_loss / total_num
            # val_bar.set_description(f'Val Epoch: [{epoch}/{self.epochs}] Loss: {average_loss:.4f}')
    return total_loss / total_num

def helper_save_model(round, client, model, path, val_acc):
    save_path = path + "_client_" + str(client)+ ".pth"
    torch.save({
        'round': round,
        'model_state_dict': model.state_dict(),
        'val_acc': val_acc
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

def train(method="FedAvg", model=None, csv_path=None, client_list=None, num_rounds=200, global_model=None, device=0, img_size=None, checkpoint=None, batch_size=8, num_workers=4, temperature=0.07, patience=20, starting_lr=1e-3):

    temp_path = ""
    for client in client_list:
        temp_path = str(client) +"_" +temp_path
    model_save_path = "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_clnet/"+ temp_path+"/" + "_model"
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)
    df = pd.read_csv(csv_path)
    criterion = Multiclass_SupConLoss().to(device)
    #get the models:
    global_unet = Res18().to(device)
    #get the dataloaders for the clients
    train_dataloaders = {}
    val_dataloaders = {}
    test_dataloaders = {}
    num_train_samples_clients = []
    local_dices_before = [[float('-inf')] for _ in range(len(client_list))]
    local_losses_before = [[float('inf')] for _ in range(len(client_list))]
    config = {
        'dataset': 'brats',
        'task': 'multiclass',
        'combine': {
            'core': ['necrosis', 'enhancing'],
            'edema': ['edema']
        }
    }
    for client in client_list:
        train_df = df[(df['client_id'] == client) & (df['split'] == "train")].reset_index(drop=True)
        num_train_samples_clients.append(len(train_df))
        train_dataset = TrainDataset(train_df, img_size, config, mode='train')
        train_dataloaders[client] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_df = df[(df['client_id'] == client) & (df['split'] == "val")].reset_index(drop=True)
        val_dataset = TrainDataset(val_df, img_size, config, mode='train')
        val_dataloaders[client] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        # test_df = df[(df['client_id'] == client) & (df['split'] == "test")].reset_index(drop=True)
        # test_dataset = ImageDataset(test_df, img_size, config, mode='test')
        # test_dataloaders[client] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    best_dice = 0.0
    best_loss = float('inf')
    rounds_since_improvement = 0
    start_round = 0
    if checkpoint!= None:
        checkpoint_path = ""
        checkpoint_dict = torch.load(checkpoint_path)
        global_unet.load_state_dict(checkpoint_dict['model_state_dict'])
        start_round = checkpoint_dict['round'] + 1
        best_dice = checkpoint_dict['best_dice']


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
        client_optimizers = [optim.SGD(list(client_unets[i].parameters()), lr = lrs[i], weight_decay=1e-5) for i in range(num_clients_per_round)]
        #freeze the global unet and segmenter
        for param in global_unet.parameters():
            param.requires_grad = False
        
        
        global_unet.to(device)


        train_losses_clients = []

        for i in range(num_clients_per_round):
            train_dataloader = train_dataloaders_cur_round[i]
            val_dataloader = val_dataloaders[client_list[i]]
            client_unet = client_unets[i]
            client_optimizer = client_optimizers[i]
                    
            #client_scheduler = client_schedulers[i]

            print("Round: ", round+1, "Client: ", i+1)

            #move the model to the device
            client_unet.to(device)

            #add all the hooks and zero out the layers
            t1 = time.time()
            train_loss_per_client = helper_train(client_unet, train_dataloader, client_optimizer, criterion, device, batch_size=batch_size)
            t2 = time.time()
            train_losses_clients.append(train_loss_per_client)
            print("Client: ", i+1, "Train Loss: ", train_losses_clients[-1])

            #validate the local model on its validation data
            val_loss = helper_validate(client_unet, val_dataloader, device, criterion, batch_size=batch_size)
            print("Client: ", i+1, "Val Loss: ", val_loss)
            #Save the model
            if val_loss < min(local_losses_before[i]):
                helper_save_model(round, client_list[i], client_unet, model_save_path, val_loss)

            local_losses_before[i].append(val_loss)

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
        val_loss = 0
        val_dice = 0

        for client in client_list:
            val_dataloader = val_dataloaders[client]
            val_loss_client = helper_validate(global_unet, val_dataloader, device, criterion, batch_size=batch_size)
            val_loss += val_loss_client
            

        val_loss /= len(client_list)
        if val_loss < best_loss:
            best_loss = val_loss
            #save the model
            helper_save_model(round, 'global_best', global_unet, model_save_path, best_loss)
            print("New best global model with val loss: ", best_loss)
            rounds_since_improvement = 0
        else:
            rounds_since_improvement +=1
        
        if round % 5 == 0:
            helper_save_model(round, 'global', global_unet, model_save_path, best_dice)
            # helper_remove_model(model_save_path, round-5, 'global')

    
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
    train(method=method, model=model, csv_path=csv_path, client_list=client_list, num_rounds=num_rounds, global_model=global_model, device=device, img_size=img_size, checkpoint=checkpoint, batch_size=batch_size, num_workers=num_workers, temperature=temperature, patience=patience, starting_lr=starting_lr)


# def helper_train(binary_model = None, multi_model = None, binary_score_model = None, multi_score_model = None, train_loader, optimizer, criterion, device, method="FedAvg", batch_size=128, task = 'binary'):
#     if task == 'binary':
#         model = binary_score_model
#     else:
#         model = multi_score_model
#     model.train()

#     train_bar = tqdm(train_loader)
#     total_loss, total_num = 0.0, 0
#     clloss_epoch={}
#     for idx, (case_batch, label_batch) in enumerate(train_bar):

#         case_batch = case_batch.to(device)
#         label_batch = label_batch.to(device)
#         if task == 'binary':
#             pred_binary, pred_multi, map_collect_binary, map_collect_multi = step(model, binary_model=binary_model, data_batch=case_batch, label_batch=label_batch, task=task)
#         else:
#             pred_binary, pred_multi, map_collect_binary, map_collect_multi = step(model, binary_model=binary_model, multi_model=multi_model, data_batch=case_batch, label_batch=label_batch, task=task)

#         optimizer.zero_grad()
#         clloss, clloss_collect = score_step(model, case_batch, label_batch, map_collect_binary, map_collect_multi)
#         clloss.backward()
#         optimizer.step()

#         total_num += case_batch.size(0)
#         total_loss += (clloss.item()) * case_batch.size(0)
#         # train_bar.set_description('Train Epoch: [{}/{}] Loss: {:.4f}'.format(epoch, self.epochs, total_loss / total_num))
    
#         for k, v in {**clloss_collect}.items():
#             clloss_epoch[k] = (clloss_epoch.get(k, 0)) + v.item()* case_batch.size(0)
    
#     for k in clloss_epoch.keys():
#         clloss_epoch[k] = clloss_epoch[k] / total_num
    
#     return total_loss / total_num, clloss_epoch

# def step(model, binary_model=None, multi_model=None, data_batch=None, label_batch=None, device="cpu", criterion=None, task="binary"):
#         logits_collect_binary, map_collect_binary = model(data_batch)
#         pred_binary = torch.sigmoid(logits_collect_binary[-1])

#         if task == "binary":
#             return pred_binary.cpu(), None, map_collect_binary, None
        
#         else:
#             # For multi-class task, we also need the multi-class model
#             logits_collect_multi, map_collect_multi = multi_model(data_batch.to(self.device))
#             pred_multi = torch.sigmoid(logits_collect_multi[-1])
#             return pred_binary.cpu(), pred_multi.cpu(), map_collect_binary, map_collect_multi

# def score_step(model, binary_model = None, multi_model = None, binary_score_model = None, data_batch = None, label_batch = None, map_collect_binary = None, map_collect_multi = None, task="binary"):

#         loss = 0
#         loss_collect = {}
#         loss_weight = [1.0, 1.0, 1.0, 1.0, 5.0] 
#         if task == "binary":
#             _, foreground, background, binary_ame_map = model(data_batch, map_collect_binary)
#             loss_collect["SimMax_Foreground_intra"] = (model.loss_weight[0]*model.smaxloss(foreground))
#             loss_collect["SimMax_background_intra"] = (model.loss_weight[1]*model.smaxloss(background))
#             loss_collect["SimMin_intra_foreground_background"] = (model.loss_weight[2]*model.sminloss_intra(foreground, background))

#         else:
#             _, binary_foreground, binary_background, binary_ame_map = binary_score_model(data_batch, map_collect_binary)

#             binary_ame_map = model.normalize_map(binary_ame_map)
#             map_collect_multi = torch.stack(map_collect_multi, dim=0)
#             map_collect= binary_ame_map * map_collect_multi
#             map_collect = map_collect.unbind(0)
#             map_collect=[map_collect[i] for i in range(len(map_collect))]
#             _, foreground, background, multi_ame_map = model(data_batch, map_collect)
        
#             loss_collect["SimMax_Foreground_intra"] = (self.loss_weight[0]*self.smaxloss(foreground))
#             loss_collect["SimMax_background_intra"] = (self.loss_weight[1]*self.smaxloss(background))
#             loss_collect["SimMin_intra_foreground_background"] = (self.loss_weight[2]*self.sminloss_intra(foreground, background))
#             loss_collect["SimMMin_inter_foreground"] = (self.loss_weight[3]*self.sminloss_inter(foreground,foreground))
#             loss_collect["Aggrement_loss"] = (self.loss_weight[4]*self.aggrementloss(binary_ame_map,multi_ame_map))

#         for k, l in loss_collect.items():
#             loss += l

#         return loss, loss_collect

# def evaluate(labels, pred):
#     out_results = [p > 0.5 for p in pred]
    
#     if labels.shape[1] > 1:
#     # Multi-class classification case
#         auc_score = roc_auc_score(labels, pred, average='macro', multi_class='ovr')
#     else:
#     # Binary classification case
#         auc_score = roc_auc_score(labels, pred, average='macro')

#     cm = multilabel_confusion_matrix(labels, out_results)
#     tn, fp, fn, tp = cm['tn'], cm['fp'], cm['fn'], cm['tp']
#     acc = (tp + tn) / (tn + fp + fn + tp + 1e-7)
#     # specificity = tn / (tn + fp + 1e-7)
#     # sensitivity = tp / (tp + fn + 1e-7)
#     # hard_accuracy = multilabel_hard_accuracy(labels, out_results)
#     return acc

# def multilabel_confusion_matrix(y_true, y_pred):
#     y_pred = np.array(y_pred)
#     y_true = np.array(y_true)
#     n_classes = y_true.shape[1]
#     results = {'tn': [], 'fp': [], 'fn': [], 'tp': []}

#     for i in range(n_classes):
#         tn, fp, fn, tp = confusion_matrix(y_true[:, i], y_pred[:, i], labels=[0, 1]).ravel()
#         results['tn'].append(tn)
#         results['fp'].append(fp)
#         results['fn'].append(fn)
#         results['tp'].append(tp)

#     results['tn'] = np.sum(results['tn'])
#     results['fp'] = np.sum(results['fp'])
#     results['fn'] = np.sum(results['fn'])
#     results['tp'] = np.sum(results['tp'])

#     return results


# def multilabel_hard_accuracy(y_true, y_pred):
#     y_pred = np.array(y_pred)
#     y_true = np.array(y_true)
#     correct = sum(np.array_equal(y_true[i], y_pred[i]) for i in range(y_true.shape[0]))
#     return correct / y_true.shape[0]

# def helper_validate(model, val_loader, device, criterion, batch_size=128):
#     model.eval()
#     val_bar = val_loader
#     total_loss, total_num = 0.0, 0
#     val_labels, pred_results = [], []

#     with torch.no_grad():
#         for case_batch, label_batch in val_bar:
#             loss, pred_batch, _ = step(model, case_batch, label_batch, device=device, criterion=criterion)
#             total_num += case_batch.size(0)
#             total_loss += loss.item() * case_batch.size(0)
#             # val_bar.set_description(f'Val Epoch: [{epoch}/{self.epochs}] Loss: {total_loss / total_num:.4f}')
#             pred_results.append(pred_batch)
#             val_labels.append(label_batch.detach().cpu())

#     pred_results = torch.cat(pred_results, dim=0).numpy()
#     val_labels = torch.cat(val_labels, dim=0).numpy()
#     acc = evaluate(val_labels, pred_results)
#     return acc