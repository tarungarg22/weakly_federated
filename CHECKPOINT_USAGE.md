# Checkpoint Usage Guide

## Overview
Both training scripts (`train_federated_with_modality_alignment.py` and `train_federated_multiclass_with_modality_alignment.py`) now support checkpoint saving and loading.

## Automatic Checkpoint Saving

Checkpoints are automatically saved **every 5 rounds** with the following naming convention:

### Global UNet Model
```
{save_dir}/{clients}/unet_round_{round}_client_global.pth
```

### Local Modality Models (per client)
```
{save_dir}/{clients}/modality_round_{round}_client_{client_id}.pth
```

## What Gets Saved

Each checkpoint contains:
1. **Round number** - The training round when saved
2. **Model state dict** - Complete model parameters
3. **Validation accuracy** - Performance metric
4. **Alignment state dict** - Alignment loss parameters (prototypes, etc.)

## Automatic Cleanup

To save disk space, checkpoints from **10 rounds ago** are automatically deleted.
- Example: When saving round 15, round 5 checkpoints are deleted
- This keeps only the 2 most recent checkpoints at any time

## Resuming from Checkpoint

If your training breaks (e.g., at round 27), you can resume from the last checkpoint:

### Example: Resume from Round 25

```bash
# Binary Classification
python train_federated_with_modality_alignment.py \
    --checkpoint 25 \
    --alignment_type combined \
    --alignment_weight 0.1 \
    --gpu 0

# Multiclass Classification
python train_federated_multiclass_with_modality_alignment.py \
    --checkpoint 25 \
    --alignment_type combined \
    --alignment_weight 0.1 \
    --gpu 0
```

### What Happens When Loading

1. Script looks for checkpoint files:
   - `_unet_round_25_client_global.pth`
   - `_modality_round_25_client_{client_id}.pth` for each client

2. Loads:
   - Global UNet weights
   - Local modality model weights for each client
   - Alignment loss state (prototypes, statistics)
   - Best validation accuracy

3. Training continues from round **26** onwards

## Finding Available Checkpoints

To see which checkpoints are available:

```bash
# Navigate to your experiment directory
cd /path/to/save_dir/{clients}/

# List all checkpoints
ls -lh *_round_*

# Example output:
# _unet_round_5_client_global.pth
# _unet_round_10_client_global.pth
# _unet_round_15_client_global.pth
# _modality_round_15_client_4.pth
# _modality_round_15_client_6.pth
# _modality_round_15_client_13.pth
# _modality_round_15_client_20.pth
```

## Best Model Saving

In addition to periodic checkpoints, the **best model** is saved whenever validation accuracy improves:

```
{save_dir}/{clients}/_best_global.pth
{save_dir}/{clients}/_best_client_{client_id}.pth
```

These are never deleted and represent your best performing model.

## Error Handling

### Checkpoint Not Found
If the specified checkpoint doesn't exist:
```
Warning: Checkpoint .../unet_round_25_client_global.pth not found, starting from scratch
```
Training will start from round 0 instead.

### Missing Client Checkpoint
If a client's modality model checkpoint is missing:
```
Warning: No modality checkpoint found for client 4 at round 25
```
Training continues but that client starts with a fresh modality model.

## Common Use Cases

### 1. Training Interrupted
```bash
# Your training stopped at round 27
# Check available checkpoints
ls *_round_* | grep -o 'round_[0-9]*' | sort -u

# Output: round_5, round_10, round_15, round_20, round_25
# Resume from round 25
python train_federated_with_modality_alignment.py --checkpoint 25 ...
```

### 2. Experimenting with Hyperparameters
```bash
# Train for 30 rounds with alignment_weight=0.1
python train_federated_with_modality_alignment.py \
    --alignment_weight 0.1 \
    --num_rounds 30

# Continue from round 25 with stronger alignment
python train_federated_with_modality_alignment.py \
    --checkpoint 25 \
    --alignment_weight 0.5 \
    --num_rounds 50
```

### 3. Server Maintenance / Spot Instance
```bash
# Before maintenance window, note last checkpoint
# After restart, resume
python train_federated_with_modality_alignment.py --checkpoint 45 ...
```

## Tips

1. **Check disk space** - Checkpoints can be large (100-500MB each)
2. **Monitor checkpoints** - Verify they're being saved correctly
3. **Keep best models** - Always save the `_best_global.pth` files separately
4. **Document rounds** - Note which round corresponds to experiments
5. **Backup important checkpoints** - Copy to secure storage before cleanup

## Technical Details

### Checkpoint Structure (PyTorch)
```python
{
    'round': 25,                           # Training round
    'model_state_dict': OrderedDict(...),  # Model parameters
    'val_acc': 0.8542,                     # Validation accuracy
    'alignment_state_dict': OrderedDict(...) # Alignment parameters (prototypes)
}
```

### Loading Process
```python
checkpoint_dict = torch.load(checkpoint_path)
model.load_state_dict(checkpoint_dict['model_state_dict'])
start_round = checkpoint_dict['round'] + 1  # Continue from next round
best_acc = checkpoint_dict['val_acc']
```
