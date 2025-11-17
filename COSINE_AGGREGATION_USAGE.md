# Cosine Similarity-Based Aggregation Methods

This document describes the three cosine similarity-based aggregation methods implemented in the federated learning framework.

## Overview

All three methods start from **round 11** by default (configurable with `--cosine_start_round`). Before round 11, standard FedAvg is used. The **classification head is always excluded** from cosine-based weighting.

## Method 1: Layer-wise Cosine Similarity (`layer_wise`)

**How it works:**
1. For each layer (conv, bn, etc.), compute cosine similarity between each client's layer weights and the global model's layer weights from the previous round
2. Normalize these similarities across clients **per layer**
3. Each layer gets its own set of client weights
4. Update each layer separately with its layer-specific weights

**Key Feature:** Different layers can have different client contributions

**Usage:**
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --cosine_agg_method layer_wise \
    --cosine_start_round 11
```

**Best for:** When different layers converge at different rates across clients

---

## Method 2: Filter-wise Client Cosine (`filter_wise_client`)

**How it works:**
1. For each client, compute cosine similarity for each filter with the global model
2. Normalize these similarities **within each client** (min-max normalization to [0,1])
3. Multiply each filter by its normalized cosine weight
4. Then apply standard FedAvg with data-based weights

**Key Feature:** Each client's filters are weighted by how well they align with the global model

**Usage:**
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --cosine_agg_method filter_wise_client \
    --cosine_start_round 11
```

**Best for:** When you want to downweight filters within each client that deviate from the global model

---

## Method 3: Filter-wise Global Cosine (`filter_wise_global`)

**How it works:**
1. For each filter position, collect cosine similarities from all clients
2. Normalize these similarities **across clients for each filter** (min-max normalization)
3. Multiply each client's filter by its normalized cosine weight for that filter
4. Then apply data-based FedAvg weights

**Key Feature:** Each filter position competes across clients - clients with higher similarity get more influence for that specific filter

**Usage:**
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --cosine_agg_method filter_wise_global \
    --cosine_start_round 11
```

**Best for:** Fine-grained control where each filter is weighted independently based on cross-client similarity

---

## Comparison

| Method | Granularity | Normalization Scope | Computation Cost |
|--------|-------------|---------------------|------------------|
| `layer_wise` | Per layer | Across clients per layer | Low |
| `filter_wise_client` | Per filter | Within each client | Medium |
| `filter_wise_global` | Per filter | Across clients per filter | High |

## Example Commands

### Standard FedAvg (no cosine):
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --save_dir ./checkpoints/baseline/
```

### With Layer-wise Cosine:
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --cosine_agg_method layer_wise \
    --cosine_start_round 11 \
    --save_dir ./checkpoints/layer_wise_cosine/
```

### With Filter-wise Client Cosine:
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --cosine_agg_method filter_wise_client \
    --cosine_start_round 11 \
    --save_dir ./checkpoints/filter_wise_client_cosine/
```

### With Filter-wise Global Cosine:
```bash
python train_federated_with_statistical_prototypes.py \
    --clients 4,6,13,20 \
    --csv_path all_data_cleaned_with_splits.csv \
    --alignment_type higher_order \
    --cosine_agg_method filter_wise_global \
    --cosine_start_round 11 \
    --save_dir ./checkpoints/filter_wise_global_cosine/
```

## Tips

1. **Start Round:** You can experiment with different start rounds (e.g., 5, 10, 15) using `--cosine_start_round`
2. **Monitoring:** Check the console output - it will print which aggregation method is being used each round
3. **Combination:** These methods work with any alignment type (statistics, higher_order, etc.)
4. **Classification Head:** Always uses standard FedAvg regardless of method chosen

## Implementation Details

- **Cosine Similarity:** Computed using PyTorch's `F.cosine_similarity`
- **Negative Values:** Clamped to 0 (negative similarity means opposite direction)
- **Normalization:** Min-max scaling to [0, 1] range
- **Fallback:** If all similarities are 0, falls back to data-based weights
