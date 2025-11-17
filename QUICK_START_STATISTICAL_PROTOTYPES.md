# Quick Start Guide: Statistical Prototypes

## What are Statistical Prototypes?

Instead of learnable prototypes that change during training, **statistical prototypes** are computed directly from features:
- Mean, Std (baseline)
- Skewness, Kurtosis (distribution shape)
- Percentiles (robust quartiles)
- Histogram bins (full distribution)
- Spectral bands (texture/frequency)

**Key insight:** These are FIXED targets computed from data, so all clients align to the SAME prototypes → guaranteed alignment!

## Quick Commands

### Run a single experiment (binary):
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path results/tumor_result.csv \
    --alignment_type higher_order \
    --alignment_weight 0.1
```

### Run aggregation network experiment:
```bash
# First, update pretrained model paths
python train_federated_agg_net_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path results/tumor_result.csv \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --bin_pretrained_paths '{"4": "path/to/client_4.pth", ...}' \
    --bin_modality_pretrained_paths '{"4": "path/to/modality_4.pth", ...}'
```

### Run all experiments:
```bash
# Binary (7 experiments)
bash run_statistical_prototype_experiments.sh

# Multiclass (5 experiments)
bash run_multiclass_statistical_prototype_experiments.sh

# Aggregation network (5 experiments)
bash run_agg_net_statistical_prototype_experiments.sh
```

## Which Alignment Type to Choose?

| Type | What it does | When to use |
|------|-------------|-------------|
| `statistics` | Mean + Std only | Baseline comparison |
| `higher_order` | + Skewness, Kurtosis, Percentiles, Energy, Correlation | **Recommended!** Most comprehensive |
| `histogram` | Full distribution matching (32 bins) | Complex distributions |
| `spectral` | Frequency domain matching (8 bands) | Different textures |
| `all_stats` | Everything combined | Maximum alignment |

**Default recommendation:** `higher_order` with `alignment_weight=0.1`

## Expected Behavior

### During Training:
```
Round 1:
  Client 4 (FLAIR): mean=[0.5, 0.3, 0.7], skewness=[0.2, -0.1, 0.3]
  Client 6 (FLAIR+T1CE): mean=[0.6, 0.4, 0.5], skewness=[0.3, 0.1, -0.2]
  → Server aggregates: global_mean=[0.55, 0.35, 0.6], global_skewness=[0.25, 0, 0.05]

Round 2:
  Clients align toward global statistics
  → Local statistics get closer to global

Round 50:
  All clients have similar statistics
  → Features aligned! ✅
```

## Troubleshooting

### Alignment loss is high (>1.0):
- Increase `--alignment_weight` to 0.2
- Check features aren't NaN (print them)
- Reduce learning rate

### Task loss increases:
- Decrease `--alignment_weight` to 0.05
- Use simpler alignment (just `statistics`)
- Train longer (alignment needs time)

### Memory issues:
- Reduce `--batch_size`
- Use fewer alignment types (not `all_stats`)
- Disable spectral (most expensive)

## Monitoring Alignment

Add this to check if it's working:

```python
# In training loop:
if round % 10 == 0:
    print(f"Global mean: {alignment_loss.global_mean}")
    print(f"Global std: {alignment_loss.global_std}")
    # Should stabilize over rounds
```

## Files Overview

```
train_federated_with_statistical_prototypes.py
  ├─ Uses SimpleUNet (modality model)
  ├─ Uses Res18_Classifier (classifier)
  └─ Supports 5 alignment types

federated_modality_alignment_losses.py
  ├─ HigherOrderStatisticsAlignmentLoss
  ├─ HistogramPrototypeAlignmentLoss
  └─ SpectralPrototypeAlignmentLoss

run_statistical_prototype_experiments.sh
  └─ Runs 7 experiments automatically
```

## Key Parameters

```bash
--alignment_type higher_order   # Which statistics to use
--alignment_weight 0.1          # How much to weight alignment (vs task loss)
--num_rounds 100                # Federated learning rounds
--clients 4,6,13,20            # Which clients
--learning_rate 1e-4           # Adam learning rate
```

## Example Output

```
Round 1/100
Training Client 4...
  Task Loss: 0.6543
  Align Loss: 1.2341  ← High initially
  Val Acc: 0.7234

Round 50/100
Training Client 4...
  Task Loss: 0.3421
  Align Loss: 0.1234  ← Lower (aligned!)
  Val Acc: 0.8567

Aggregating models...
  Aggregated 9 statistical prototypes
  Global mean: tensor([0.55, 0.35, 0.60])
  Global std: tensor([0.22, 0.18, 0.25])
```

## Questions?

**Q: Better than learnable prototypes?**
A: Yes for alignment! Learnable prototypes are moving targets. Statistical prototypes are fixed → guaranteed alignment.

**Q: Computational cost?**
A: Low! Computing stats is cheap. Only spectral (FFT) is slightly expensive.

**Q: Privacy?**
A: Safe! Only statistics shared (e.g., mean=[0.5, 0.3, 0.7]), NOT raw images.

---

**Ready to run?** Start with:
```bash
python train_federated_with_statistical_prototypes.py \
    --csv_path results/tumor_result.csv \
    --alignment_type higher_order
```
