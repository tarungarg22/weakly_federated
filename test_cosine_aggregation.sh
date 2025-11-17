#!/bin/bash

# Test script to demonstrate the three cosine similarity-based aggregation methods
# Make sure to update the CSV_PATH and other parameters as needed

CSV_PATH="all_data_cleaned_with_splits.csv"
NUM_ROUNDS=100
BATCH_SIZE=128
CLIENTS="4,6,13,20"
DEVICE="cuda:0"
BASE_SAVE_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_cosine"

echo "=========================================="
echo "Cosine Similarity Aggregation Experiments"
echo "=========================================="

# Baseline: Standard FedAvg (no cosine)
echo ""
echo "Experiment 0: Baseline (Standard FedAvg)"
python train_federated_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --csv_path $CSV_PATH \
    --device $DEVICE \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --save_dir ${BASE_SAVE_DIR}/baseline_no_cosine/ \
    --cosine_agg_method None

# Method 1: Layer-wise Cosine Similarity
echo ""
echo "Experiment 1: Layer-wise Cosine Similarity"
python train_federated_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --csv_path $CSV_PATH \
    --device $DEVICE \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --save_dir ${BASE_SAVE_DIR}/layer_wise_cosine/ \
    --cosine_agg_method layer_wise \
    --cosine_start_round 11

# Method 2: Filter-wise Client Cosine
echo ""
echo "Experiment 2: Filter-wise Client Cosine"
python train_federated_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --csv_path $CSV_PATH \
    --device $DEVICE \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --save_dir ${BASE_SAVE_DIR}/filter_wise_client_cosine/ \
    --cosine_agg_method filter_wise_client \
    --cosine_start_round 11

# Method 3: Filter-wise Global Cosine
echo ""
echo "Experiment 3: Filter-wise Global Cosine"
python train_federated_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --csv_path $CSV_PATH \
    --device $DEVICE \
    --alignment_type higher_order \
    --alignment_weight 0.1 \
    --save_dir ${BASE_SAVE_DIR}/filter_wise_global_cosine/ \
    --cosine_agg_method filter_wise_global \
    --cosine_start_round 11

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
