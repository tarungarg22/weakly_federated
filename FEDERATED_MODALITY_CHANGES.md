# Federated Training with Local Modality Models - Changes Summary

## Overview
Modified the federated training pipeline to include **client-specific local modality models** that process data before the global UNet. Each client has its own modality model that is NOT aggregated, while the UNet weights are still aggregated across clients.

## Architecture Flow
```
Client Data → Local Modality Model (client-specific) → Global UNet (aggregated) → Predictions
```

## Key Changes

### 1. Model Architecture
- **Global UNet**: `Res18_Classifier` - weights are aggregated via FedAvg
- **Local Modality Models**: `SimpleUNet` - one per client, weights stay local (NOT aggregated)

### 2. Modified Functions

#### `helper_train()`
- **Before**: Single model + single optimizer
- **After**: Two models (UNet + modality) + two optimizers
- Both models are trained simultaneously with their respective optimizers

#### `step()`
- **Before**: Data → UNet → Predictions
- **After**: Data → Modality Model → UNet → Predictions
- Modality features are passed to the UNet

#### `helper_validate()`
- **Before**: Single model validation
- **After**: Two-model validation (modality model → UNet)

### 3. Training Loop Changes

**Per-Client Setup**:
- Each client gets a copy of the global UNet (will be aggregated)
- Each client has its own persistent local modality model (NOT aggregated)
- Two optimizers per client:
  - `client_unet_optimizer`: Updates UNet copy
  - `client_modality_optimizer`: Updates local modality model

**Training**:
- Both models trained together
- Gradients backpropagate through both models
- Both optimizers step

**Aggregation**:
- ✓ UNet weights are aggregated using FedAvg
- ✗ Local modality model weights are NOT aggregated (stay client-specific)

### 4. Model Saving

**Per Client** (when validation improves):
- Saves UNet: `{model_save_path}_unet_client_{client_id}.pth`
- Saves Local Modality Model: `{model_save_path}_modality_client_{client_id}.pth`

**Global** (best across all clients):
- Saves aggregated UNet: `{model_save_path}_unet_client_global_best.pth`
- Local modality models remain client-specific (not saved as global)

### 5. Checkpoint Loading

**If checkpoint exists**:
- Loads global UNet checkpoint
- Loads each client's local modality model checkpoint independently

## Benefits

1. **Client Personalization**: Each client can learn modality-specific features suited to their data distribution
2. **Heterogeneous Modalities**: Different clients can have different modality configurations (via `config['clients']`)
3. **Privacy**: Modality model weights never leave the client
4. **Global Generalization**: UNet still benefits from federated aggregation

## Usage Example

```python
config = {
    'dataset': 'brats',
    'task': 'binary',
    'combine': None,
    'clients': {
        "4": ["flair"],                    # Client 4: single modality
        "6": ["flair", "t1ce"],           # Client 6: two modalities
        "13": ["t1ce", "t2"],             # Client 13: different two
        "20": ["flair", "t2"],            # Client 20: another pair
    }
}

# Run federated training
python train_federated_cnet_2nd_binary.py \
    --clients "[4,6,13,20]" \
    --num_rounds 200 \
    --batch_size 8 \
    --gpu 0
```

## Model Flow Diagram

```
┌─────────────────────────────────────────────────────────┐
│                    Federated Round                       │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Client 1: flair → [Local Mod1] → [UNet Copy1] → Pred  │
│  Client 2: f+t1ce → [Local Mod2] → [UNet Copy2] → Pred │
│  Client 3: t1ce+t2 → [Local Mod3] → [UNet Copy3] → Pred│
│  Client 4: f+t1ce+t2 → [Local Mod4] → [UNet Copy4] → Pred│
│                                                          │
│                         ↓↓↓↓                            │
│                                                          │
│              Aggregate ONLY UNet weights                 │
│              (Local Mod1-4 stay separate)               │
│                                                          │
│                         ↓↓↓                             │
│                                                          │
│                   Global UNet ← FedAvg                  │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Files Modified
- `train_federated_cnet_2nd_binary.py` - Main training script

## Notes
- Local modality models can have different architectures per client if needed
- Current implementation uses `SimpleUNet(in_channels=3)` for all clients
- To use different modality model architectures per client, modify the `local_modality_models` dictionary initialization
