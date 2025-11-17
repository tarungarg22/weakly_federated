#!/bin/bash

# Run Aggregation Network with Statistical Prototype Alignment Experiments
# Requires pretrained binary classifiers and modality models

CSV_PATH="all_data_cleaned_with_splits.csv"
NUM_ROUNDS=100
EPOCHS=5
BATCH_SIZE=128
IMG_SIZE=224
NUM_WORKERS=4
LEARNING_RATE=1e-3
CLIENTS="4,6,13,20"
DEVICE_BINARY="cuda:1"
DEVICE_MULTI="cuda:1"
NUM_CLASSES=2

# Base path for pretrained models
BASE_PATH="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg"

echo "=========================================="
echo "Aggregation Network Statistical Prototype Experiments"
echo "=========================================="
echo "Base Path: $BASE_PATH"
echo "=========================================="

# Experiment 1: Baseline - Mean + Std
# echo ""
# echo "AggNet Exp 1: Basic Statistics (Mean + Std)"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp1_basic/ \
#     --device $DEVICE_BINARY \
#     --task binary \
#     --num_classes 1 \
#     --alignment_type statistics \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/ \
#     --checkpoint 70


# # Experiment 2: Higher-Order Statistics
# echo ""
# echo "AggNet Exp 2: Higher-Order Statistics"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp2_higher_order/ \
#     --device $DEVICE_BINARY \
#     --task binary \
#     --num_classes 1 \
#     --alignment_type higher_order \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/ \
#     --checkpoint 65
# Experiment 3: Histogram Prototypes
echo ""
# echo "AggNet Exp 3: Histogram Prototypes"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp3_histogram/ \
#     --device $DEVICE_BINARY \
#     --task binary \
#     --num_classes 1 \
#     --alignment_type histogram \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp3_histogram/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp3_histogram/

Experiment 4: Spectral Prototypes
echo ""
echo "AggNet Exp 4: Spectral Prototypes"
python train_federated_agg_net_with_statistical_prototypes.py \
    --clients $CLIENTS \
    --num_rounds $NUM_ROUNDS \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --img_size $IMG_SIZE \
    --num_workers $NUM_WORKERS \
    --csv_path $CSV_PATH \
    --learning_rate $LEARNING_RATE \
    --save_dir ${BASE_PATH}/agg_net_binary_personalization/exp_5/agg_net_stat_proto_exp4_spectral/ \
    --device $DEVICE_BINARY \
    --task binary \
    --num_classes 1 \
    --alignment_type spectral \
    --alignment_weight 0.1 \
    --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_5/stat_proto_exp4_spectral/ \
    --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_5/stat_proto_exp4_spectral/ \
    --checkpoint 15

# # Experiment 5: All Statistical Prototypes
# echo ""
# echo "AggNet Exp 5: All Statistical Prototypes"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp5_all_stats/ \
#     --device $DEVICE_BINARY \
#     --task binary \
#     --num_classes 1 \
#     --alignment_type all_stats \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/

# echo ""
# echo "=========================================="
# echo "Binary aggregation network experiments completed!"
# echo "=========================================="

# ============================================
# MULTICLASS EXPERIMENTS
# ============================================

echo ""
echo "=========================================="
echo "Starting Multiclass Aggregation Network Experiments"
echo "=========================================="

# Multiclass Experiment 1: Basic Statistics
# echo ""
# echo "Multiclass AggNet Exp 1: Basic Statistics"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp1_basic/ \
#     --device $DEVICE_MULTI \
#     --task multiclass \
#     --num_classes $NUM_CLASSES \
#     --alignment_type statistics \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp1_basic/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp1_basic/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp1_basic/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp1_basic/ \
#     --checkpoint 25

# # Multiclass Experiment 2: Higher-Order Statistics
# echo ""
# echo "Multiclass AggNet Exp 2: Higher-Order Statistics"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp2_higher_order/ \
#     --device $DEVICE_MULTI \
#     --task multiclass \
#     --num_classes $NUM_CLASSES \
#     --alignment_type higher_order \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp2_higher_order/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp2_higher_order/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp2_higher_order/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp2_higher_order/

# # Multiclass Experiment 3: Histogram Prototypes
# echo ""
# echo "Multiclass AggNet Exp 3: Histogram Prototypes"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp3_histogram/ \
#     --device $DEVICE_MULTI \
#     --task multiclass \
#     --num_classes $NUM_CLASSES \
#     --alignment_type histogram \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp3_histogram/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp3_histogram/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp3_histogram/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp3_histogram/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp3_histogram/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp3_histogram/

# # Multiclass Experiment 4: Spectral Prototypes
# echo ""
# echo "Multiclass AggNet Exp 4: Spectral Prototypes"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp4_spectral/ \
#     --device $DEVICE_MULTI \
#     --task multiclass \
#     --num_classes $NUM_CLASSES \
#     --alignment_type spectral \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp4_spectral/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp4_spectral/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp4_spectral/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp4_spectral/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp4_spectral/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp4_spectral/

# # Multiclass Experiment 5: All Statistical Prototypes
# echo ""
# echo "Multiclass AggNet Exp 5: All Statistical Prototypes"
# python train_federated_agg_net_with_statistical_prototypes.py \
#     --clients $CLIENTS \
#     --num_rounds $NUM_ROUNDS \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE \
#     --img_size $IMG_SIZE \
#     --num_workers $NUM_WORKERS \
#     --csv_path $CSV_PATH \
#     --learning_rate $LEARNING_RATE \
#     --save_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp5_all_stats/ \
#     --device $DEVICE_MULTI \
#     --task multiclass \
#     --num_classes $NUM_CLASSES \
#     --alignment_type all_stats \
#     --alignment_weight 0.1 \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp5_all_stats/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp5_all_stats/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp5_all_stats/

# echo ""
# echo "=========================================="
# echo "All aggregation network experiments completed!"
# echo "=========================================="
