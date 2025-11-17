#!/bin/bash

# Run Multiclass Statistical Prototype Alignment Experiments

CSV_PATH="all_data_cleaned_with_splits.csv"
NUM_ROUNDS=100
BATCH_SIZE=128
IMG_SIZE=224
NUM_WORKERS=4
LEARNING_RATE=1e-4
CLIENTS="4,6,13,20"
DEVICE="cuda:1"
NUM_CLASSES=2

echo "=========================================="
echo "Multiclass Statistical Prototype Experiments"
echo "=========================================="

# Experiment 1: Baseline - Mean + Std only
# echo ""
# echo "Multiclass Exp 1: Basic Statistics"
# python train_federated_multiclass_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp1_basic/ \
#     --device $DEVICE \
#     --alignment_type statistics \
#     --alignment_weight 0.1 \
#     --num_classes $NUM_CLASSES

# # Experiment 2: Higher-Order Statistics
# echo ""
# echo "Multiclass Exp 2: Higher-Order Statistics"
# python train_federated_multiclass_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp2_higher_order/ \
#     --device $DEVICE \
#     --alignment_type higher_order \
#     --alignment_weight 0.1 \
#     --num_classes $NUM_CLASSES

# Experiment 3: Histogram-based Prototypes
echo ""
echo "Multiclass Exp 3: Histogram Prototypes"
python train_federated_multiclass_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size $IMG_SIZE \
    --num_workers $NUM_WORKERS \
    --csv_path $CSV_PATH \
    --learning_rate $LEARNING_RATE \
    --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_5/multiclass_stat_proto_exp3_histogram/ \
    --device $DEVICE \
    --alignment_type histogram \
    --alignment_weight 0.1 \
    --num_classes $NUM_CLASSES

# Experiment 4: Spectral Prototypes
echo ""
echo "Multiclass Exp 4: Spectral Prototypes"
python train_federated_multiclass_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size $IMG_SIZE \
    --num_workers $NUM_WORKERS \
    --csv_path $CSV_PATH \
    --learning_rate $LEARNING_RATE \
    --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_5/multiclass_stat_proto_exp4_spectral/ \
    --device $DEVICE \
    --alignment_type spectral \
    --alignment_weight 0.1 \
    --num_classes $NUM_CLASSES

# Experiment 5: All Statistical Prototypes
# echo ""
# echo "Multiclass Exp 5: All Statistical Prototypes"
# python train_federated_multiclass_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir /mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp5_all_stats/ \
#     --device $DEVICE \
#     --alignment_type all_stats \
#     --alignment_weight 0.1 \
#     --num_classes $NUM_CLASSES

echo ""
echo "=========================================="
echo "Multiclass experiments completed!"
echo "=========================================="
