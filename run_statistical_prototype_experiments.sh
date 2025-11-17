#!/bin/bash

# Run Statistical Prototype Alignment Experiments
# This script runs federated learning with different statistical prototype alignment methods

CSV_PATH="all_data_cleaned_with_splits.csv"
NUM_ROUNDS=100
BATCH_SIZE=128
IMG_SIZE=224
NUM_WORKERS=4
LEARNING_RATE=1e-4
CLIENTS="4,6,13,20"
DEVICE="cuda:0"

echo "=========================================="
echo "Statistical Prototype Alignment Experiments"
echo "=========================================="

# Experiment 1: Baseline - Mean + Std only
# echo ""
# echo "Experiment 1: Basic Statistics (Mean + Std)"
# python train_federated_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/ \
#     --device $DEVICE \
#     --alignment_type statistics \
#     --alignment_weight 0.1

# # Experiment 2: Higher-Order Statistics
# echo ""
# echo "Experiment 2: Higher-Order Statistics (Skewness, Kurtosis, Percentiles, Energy, Correlation)"
# python train_federated_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/ \
#     --device $DEVICE \
#     --alignment_type higher_order \
#     --alignment_weight 0.1

# Experiment 3: Histogram-based Prototypes
echo ""
echo "Experiment 3: Histogram-based Prototypes"
python train_federated_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size $IMG_SIZE \
    --num_workers $NUM_WORKERS \
    --csv_path $CSV_PATH \
    --learning_rate $LEARNING_RATE \
    --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_5/stat_proto_exp3_histogram/ \
    --device $DEVICE \
    --alignment_type histogram \
    --alignment_weight 0.1

# Experiment 4: Spectral (Frequency Domain) Prototypes
echo ""
echo "Experiment 4: Spectral Prototypes"
python train_federated_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size $IMG_SIZE \
    --num_workers $NUM_WORKERS \
    --csv_path $CSV_PATH \
    --learning_rate $LEARNING_RATE \
    --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_5/stat_proto_exp4_spectral/ \
    --device $DEVICE \
    --alignment_type spectral \
    --alignment_weight 0.1

# Experiment 5: All Statistical Prototypes Combined
# echo ""
# echo "Experiment 5: All Statistical Prototypes Combined"
# python train_federated_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/ \
#     --device $DEVICE \
#     --alignment_type all_stats \
#     --alignment_weight 0.1

# # Experiment 6: Higher-Order with different alignment weights
# echo ""
# echo "Experiment 6a: Higher-Order Statistics (weight=0.05)"
# python train_federated_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_4/stat_proto_exp6a_weight_0.05/ \
#     --device $DEVICE \
#     --alignment_type higher_order \
#     --alignment_weight 0.05

# echo ""
# echo "Experiment 6b: Higher-Order Statistics (weight=0.2)"
# python train_federated_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_4/stat_proto_exp6b_weight_0.2/ \
#     --device $DEVICE \
#     --alignment_type higher_order \
#     --alignment_weight 0.2

# echo ""
# echo "=========================================="
# echo "All experiments completed!"
# echo "=========================================="
