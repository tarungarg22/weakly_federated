# Statistical Prototype Alignment for Federated Learning

This document describes the new statistical prototype-based alignment losses that provide **fixed anchors** for guaranteed modality alignment across federated clients.

## Overview

Unlike learnable prototypes that can drift during training, **statistical prototypes** are computed from data and provide fixed targets that all clients align to. This ensures strong alignment guarantees.

## New Alignment Loss Functions

### 1. HigherOrderStatisticsAlignmentLoss

Extends basic mean/std with higher-order statistical moments as prototypes.

**Statistical Prototypes:**
- **Skewness (3rd moment)**: Measures distribution asymmetry
  - Positive: tail on right (bright outliers)
  - Negative: tail on left (dark outliers)
  - Zero: symmetric distribution

- **Kurtosis (4th moment)**: Measures tail heaviness
  - High: heavy tails, more outliers
  - Low: light tails, fewer outliers
  - Normal distribution has kurtosis = 3

- **Percentiles (25th, 50th, 75th)**: Robust distribution shape
  - Better than mean/std for non-Gaussian data
  - Captures quartiles, robust to outliers

- **Energy**: Mean L2 norm per channel
  - Measures overall signal strength
  - Prevents brightness mismatch

- **Cross-channel Correlation**: 3×3 correlation matrix
  - Captures relationships between RGB channels
  - Example: If R and G are correlated in T1, enforces same in T2

**Usage:**
```python
from federated_modality_alignment_losses import HigherOrderStatisticsAlignmentLoss

loss = HigherOrderStatisticsAlignmentLoss(
    num_channels=3,
    use_skewness=True,      # Match distribution asymmetry
    use_kurtosis=True,      # Match tail heaviness
    use_percentiles=True,   # Match quartiles
    use_energy=True,        # Match signal strength
    use_correlation=True    # Match cross-channel relationships
)
```

**Why it works:**
- All clients pull toward the **same global statistics**
- Guaranteed convergence if loss → 0
- More comprehensive than just mean/std

---

### 2. HistogramPrototypeAlignmentLoss

Uses histogram bins as statistical prototypes to match full distributions.

**How it works:**
- Divides value range into N bins (default: 32)
- Each bin count becomes a prototype
- Uses KL divergence to match distributions

**Example:**
```
Value range: [-3, 3]
Bins: 32
T1 histogram: [0.05, 0.1, 0.15, 0.2, 0.25, 0.15, 0.05, 0.03, ...]
T2 must match: [0.05, 0.1, 0.15, 0.2, 0.25, 0.15, 0.05, 0.03, ...]
```

**Usage:**
```python
from federated_modality_alignment_losses import HistogramPrototypeAlignmentLoss

loss = HistogramPrototypeAlignmentLoss(
    num_channels=3,
    num_bins=32,           # Number of histogram bins
    value_range=(-3, 3)    # Expected value range
)
```

**Advantages:**
- Captures full distribution shape, not just moments
- Can handle multi-modal distributions
- Histogram bins = fixed statistical prototypes

---

### 3. SpectralPrototypeAlignmentLoss

Uses frequency domain statistics as prototypes to match texture/pattern characteristics.

**How it works:**
- Applies 2D FFT to features
- Computes energy in different frequency bands
- Low freq = smooth variations, high freq = edges/textures

**Frequency bands:**
```
Band 0: Lowest frequencies (smooth, global structure)
Band 1-6: Mid frequencies (texture, patterns)
Band 7: Highest frequencies (fine edges, noise)
```

**Usage:**
```python
from federated_modality_alignment_losses import SpectralPrototypeAlignmentLoss

loss = SpectralPrototypeAlignmentLoss(
    num_channels=3,
    num_freq_bands=8      # Number of frequency bands
)
```

**Why it's useful:**
- T1, T2, FLAIR have different texture patterns
- Matching spectral energy → similar texture characteristics
- Complements spatial statistics

---

## Training Scripts

### Binary Classification

**File:** `train_federated_with_statistical_prototypes.py`

```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --num_rounds 100 \
    --csv_path results/tumor_result.csv \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --save_dir ./checkpoints/stat_proto/
```

**Alignment Types:**
- `statistics`: Baseline (mean + std only)
- `higher_order`: Skewness, kurtosis, percentiles, energy, correlation
- `histogram`: Histogram matching (32 bins)
- `spectral`: Frequency domain matching (8 bands)
- `all_stats`: All statistical prototypes combined

### Multiclass Classification

**File:** `train_federated_multiclass_with_statistical_prototypes.py`

```bash
python train_federated_multiclass_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --num_rounds 100 \
    --csv_path results/tumor_result.csv \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --num_classes 3 \
    --save_dir ./checkpoints/multiclass_stat_proto/
```

### Aggregation Network Training

**File:** `train_federated_agg_net_with_statistical_prototypes.py`

Trains aggregation network (Res_Scoring) + modality models with statistical prototype alignment.
Requires pretrained binary classifiers and modality models.

```bash
python train_federated_agg_net_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --num_rounds 100 \
    --csv_path results/tumor_result.csv \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --task binary \
    --bin_pretrained_paths '{"4": "path/to/client_4.pth", ...}' \
    --bin_modality_pretrained_paths '{"4": "path/to/modality_4.pth", ...}'
```

---

## Running Experiments

### Binary Experiments
```bash
bash run_statistical_prototype_experiments.sh
```

This runs:
1. **Exp 1**: Basic statistics (mean + std)
2. **Exp 2**: Higher-order statistics
3. **Exp 3**: Histogram prototypes
4. **Exp 4**: Spectral prototypes
5. **Exp 5**: All statistics combined
6. **Exp 6a-6b**: Different alignment weights

### Multiclass Experiments
```bash
bash run_multiclass_statistical_prototype_experiments.sh
```

This runs similar experiments for 3-class tumor classification.

### Aggregation Network Experiments
```bash
# First, update the pretrained model paths in the script
bash run_agg_net_statistical_prototype_experiments.sh
```

This runs 5 experiments for aggregation network training with statistical prototype alignment.
**Note:** Requires pretrained binary classifiers and modality models.

---

## Comparison: Statistical vs Learnable Prototypes

| Aspect | Learnable Prototypes | Statistical Prototypes |
|--------|---------------------|------------------------|
| **Alignment Guarantee** | Weak (indirect via FedAvg) | Strong (explicit matching) |
| **Fixed Anchor** | ❌ No (both features & prototypes change) | ✅ Yes (computed from data) |
| **Convergence** | Uncertain | Guaranteed if loss → 0 |
| **Interpretability** | Hard to interpret | Easy (statistical meaning) |
| **Computation** | Higher (forward + backward) | Lower (only forward) |
| **Use Case** | Representation learning | **Modality alignment** ✅ |

**Recommendation for Alignment:** Use statistical prototypes (especially `higher_order` or `all_stats`).

---

## How It Works: Federated Flow

```
Round t:
┌─────────────────────────────────────────────┐
│ 1. Each Client Trains Locally              │
│    - Compute task loss                      │
│    - Compute alignment loss                 │
│    - Total loss = task + λ * alignment      │
│    - Update modality model to match         │
│      global statistical prototypes          │
└─────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────┐
│ 2. Client Computes Local Statistics        │
│    - Mean, std, skewness, kurtosis, ...    │
│    - Histogram bins                         │
│    - Spectral energies                      │
└─────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────┐
│ 3. Send to Server (Privacy-Preserving!)    │
│    - Only statistics sent, NOT raw data    │
│    - Example: [mean=[0.5, 0.3, 0.8],       │
│                std=[0.2, 0.15, 0.25], ...]  │
└─────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────┐
│ 4. Server Aggregates Statistics            │
│    - Weighted average across clients       │
│    - global_mean = Σ(weight_i * mean_i)    │
│    - Same for all statistics               │
└─────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────┐
│ 5. Server Sends Back Global Statistics     │
│    - All clients receive same prototypes   │
│    - Update with momentum (smooth)         │
└─────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────┐
│ 6. Next Round                               │
│    - Clients align to updated global stats │
│    - Gradual convergence to common space   │
└─────────────────────────────────────────────┘
```

**Key Property:** All clients pull toward the **same statistical prototypes** → guaranteed alignment!

---

## Hyperparameters

### Alignment Weight (`--alignment_weight`)

Controls the trade-off between task performance and alignment:

- **0.05**: Weak alignment, prioritize task loss
- **0.1**: Balanced (recommended starting point)
- **0.2**: Strong alignment, may hurt task performance
- **0.5**: Very strong alignment (for debugging alignment)

**Recommendation:** Start with 0.1, increase if modalities aren't aligning.

### Momentum (in loss modules)

Controls how fast global statistics update:

```python
new_global = momentum * old_global + (1 - momentum) * aggregated
```

- **Default: 0.9** (slow, stable updates)
- Higher (0.95): More stable, slower convergence
- Lower (0.8): Faster convergence, may be noisy

---

## Expected Results

With proper statistical prototype alignment, you should see:

1. **Feature similarity increases** across modalities
   - Mean/std converge to similar values
   - Distributions become more similar

2. **Improved generalization** 
   - Models work better across different modalities
   - Lower variance in performance across clients

3. **Privacy preserved**
   - Only statistics shared, not raw images
   - Statistics are low-dimensional (e.g., 3-6 values per statistic)

---

## Debugging Tips

### Check if alignment is working:

```python
# During training, monitor:
print(f"Global mean: {alignment_loss.global_mean}")
print(f"Local mean: {features.mean(dim=[0,2,3])}")
# These should converge over rounds
```

### If alignment loss is too high:

1. Increase `--alignment_weight`
2. Decrease learning rate
3. Check if features are in reasonable range (not NaN/inf)

### If task loss increases:

1. Decrease `--alignment_weight`
2. Use fewer statistical prototypes (e.g., just `higher_order` instead of `all_stats`)

---

## Files Created

1. **`train_federated_with_statistical_prototypes.py`**: Binary training with statistical prototypes
2. **`train_federated_multiclass_with_statistical_prototypes.py`**: Multiclass training
3. **`train_federated_agg_net_with_statistical_prototypes.py`**: Aggregation network training
4. **`run_statistical_prototype_experiments.sh`**: Run all binary experiments
5. **`run_multiclass_statistical_prototype_experiments.sh`**: Run all multiclass experiments
6. **`run_agg_net_statistical_prototype_experiments.sh`**: Run all aggregation network experiments
7. **`federated_modality_alignment_losses.py`**: Updated with new loss functions

---

## Citation

If you use these statistical prototype alignment methods, consider citing:

- Higher-order moments for distribution matching
- Histogram matching for domain adaptation
- Spectral/frequency domain methods for texture alignment

---

## Questions?

- **Q: Which statistical prototypes to use?**
  - A: Start with `higher_order` (most comprehensive). Try `all_stats` if results aren't good enough.

- **Q: Why not just use mean/std?**
  - A: Mean/std are first and second moments. Higher-order moments capture asymmetry (skewness) and tail behavior (kurtosis) that mean/std miss.

- **Q: Is this better than learnable prototypes?**
  - A: For **alignment**, yes! Learnable prototypes are good for representation learning but weak for guaranteed alignment.

- **Q: What's the computational cost?**
  - A: Minimal! Computing statistics is cheap. Most expensive is `spectral` (FFT), but still fast.
