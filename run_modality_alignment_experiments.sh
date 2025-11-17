"""
Run Script for Modality Alignment Experiments

This script runs different modality alignment strategies and compares them.
"""

#!/bin/bash

# Base parameters
CSV_PATH="/home/tarun/weakly_federated/all_data_cleaned_with_splits.csv"
CLIENTS="[4,6,13,20]"
NUM_ROUNDS=100
BATCH_SIZE=128
NUM_WORKERS=4
IMG_SIZE="[224]"
GPU=1
BASE_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_3/"

echo "Starting Modality Alignment Experiments..."
echo "==========================================="

# Experiment 1: Statistics-based alignment
echo ""
echo "Experiment 1: Feature Statistics Alignment"
echo "-------------------------------------------"
python train_federated_with_modality_alignment.py \
  --csv_path $CSV_PATH \
  --clients "$CLIENTS" \
  --num_rounds $NUM_ROUNDS \
  --batch_size $BATCH_SIZE \
  --num_workers $NUM_WORKERS \
  --gpu $GPU \
  --img_size $IMG_SIZE \
  --alignment_type statistics \
  --alignment_weight 0.1 \
  --save_dir "${BASE_DIR}modality_alignment_stats/" \

# Experiment 2: Prototype-based alignment
# echo ""
# echo "Experiment 2: Prototype-based Alignment"
# echo "----------------------------------------"
# python train_federated_with_modality_alignment.py \
#   --csv_path $CSV_PATH \
#   --clients "$CLIENTS" \
#   --num_rounds $NUM_ROUNDS \
#   --batch_size $BATCH_SIZE \
#   --num_workers $NUM_WORKERS \
#   --gpu $GPU \
#   --img_size $IMG_SIZE \
#   --alignment_type prototypes \
#   --alignment_weight 0.1 \
#   --save_dir "${BASE_DIR}modality_alignment_proto/" \

# Experiment 3: Combined alignment (statistics + prototypes + normalization)
echo ""
echo "Experiment 3: Combined Alignment (Stats + Prototypes + Norm)"
echo "-------------------------------------------------------------"
python train_federated_with_modality_alignment.py \
  --csv_path $CSV_PATH \
  --clients "$CLIENTS" \
  --num_rounds $NUM_ROUNDS \
  --batch_size $BATCH_SIZE \
  --num_workers $NUM_WORKERS \
  --gpu $GPU \
  --img_size $IMG_SIZE \
  --alignment_type combined \
  --alignment_weight 0.1 \
  --save_dir "${BASE_DIR}modality_alignment_combined/" \

# Experiment 4: Combined with higher alignment weight
# echo ""
# echo "Experiment 4: Combined Alignment (Higher Weight)"
# echo "-------------------------------------------------"
# python train_federated_with_modality_alignment.py \
#   --csv_path $CSV_PATH \
#   --clients "$CLIENTS" \
#   --num_rounds $NUM_ROUNDS \
#   --batch_size $BATCH_SIZE \
#   --num_workers $NUM_WORKERS \
#   --gpu $GPU \
#   --img_size $IMG_SIZE \
#   --alignment_type combined \
#   --alignment_weight 0.5 \
#   --save_dir "${BASE_DIR}modality_alignment_combined_w05/" \

# Baseline: No alignment (original training)
# echo ""
# echo "Baseline: Original Training (No Alignment)"
# echo "------------------------------------------"
# python train_federated_cnet_2nd_binary.py \
#   --csv_path $CSV_PATH \
#   --clients "$CLIENTS" \
#   --num_rounds $NUM_ROUNDS \
#   --batch_size $BATCH_SIZE \
#   --num_workers $NUM_WORKERS \
#   --gpu $GPU \
#   --img_size $IMG_SIZE \
#   --save_dir "${BASE_DIR}baseline_no_alignment/"

echo ""
echo "All experiments completed!"
echo "=========================="
echo "Results saved to: $BASE_DIR"
