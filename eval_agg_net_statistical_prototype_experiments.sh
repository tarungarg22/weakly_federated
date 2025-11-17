#!/bin/bash

# Evaluation Script for Aggregation Network with Statistical Prototype Alignment
# This script evaluates trained aggregation network models

CSV_PATH="all_data_cleaned_with_splits.csv"
NUM_ROUNDS=100
BATCH_SIZE=128
IMG_SIZE="[224]"
NUM_WORKERS=4
CLIENTS="[4,6,13,20]"
DEVICE_BINARY="cuda:0"
DEVICE_MULTI="cuda:0"

# Base path for pretrained models
BASE_PATH="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg"

echo "=========================================="
echo "Aggregation Network Statistical Prototype Evaluation"
echo "=========================================="
echo "Base Path: $BASE_PATH"
echo "=========================================="


echo ""
echo "=========================================="
echo "Starting Multiclass Aggregation Network Evaluations"
echo "=========================================="

# Multiclass Evaluation 1: Basic Statistics
# echo ""
# echo "Eval Multiclass AggNet Exp 1: Basic Statistics"
# python train_federated_agg_net_eval.py \
#     --clients "$CLIENTS" \
#     --method FedAvg \
#     --csv_path $CSV_PATH \
#     --num_rounds $NUM_ROUNDS \
#     --img_size "$IMG_SIZE" \
#     --batch_size $BATCH_SIZE \
#     --num_workers $NUM_WORKERS \
#     --temperature 0.07 \
#     --patience 20 \
#     --starting_lr 1e-3 \
#     --gpu 0 \
#     --task multiclass \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/20_13_6_4_/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp1_basic/20_13_6_4_/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp1_basic/20_13_6_4_/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp1_basic/20_13_6_4_/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp1_basic/20_13_6_4_/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp1_basic/20_13_6_4_/ \
#     --multi_score_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp1_basic/20_13_6_4_/ \
#     --multi_score_modality_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp1_basic/20_13_6_4_/

# Multiclass Evaluation 2: Higher-Order Statistics
echo ""
# echo "Eval Multiclass AggNet Exp 2: Higher-Order Statistics"
# python train_federated_agg_net_eval.py \
#     --clients "$CLIENTS" \
#     --method FedAvg \
#     --csv_path $CSV_PATH \
#     --num_rounds $NUM_ROUNDS \
#     --img_size "$IMG_SIZE" \
#     --batch_size $BATCH_SIZE \
#     --num_workers $NUM_WORKERS \
#     --temperature 0.07 \
#     --patience 20 \
#     --starting_lr 1e-3 \
#     --gpu 0 \
#     --task multiclass \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_4/stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_4/multiclass_stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_4/agg_net_stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --multi_score_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp2_higher_order/20_13_6_4_/ \
#     --multi_score_modality_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_4/multiclass_agg_net_stat_proto_exp2_higher_order/20_13_6_4_/

# # Multiclass Evaluation 3: Histogram Prototypes
# echo ""
# echo "Eval Multiclass AggNet Exp 3: Histogram Prototypes"
# python train_federated_agg_net_eval.py \
#     --clients "$CLIENTS" \
#     --method FedAvg \
#     --csv_path $CSV_PATH \
#     --num_rounds $NUM_ROUNDS \
#     --img_size "$IMG_SIZE" \
#     --batch_size $BATCH_SIZE \
#     --num_workers $NUM_WORKERS \
#     --temperature 0.07 \
#     --patience 20 \
#     --starting_lr 1e-3 \
#     --gpu 0 \
#     --task multiclass \
#     --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_5/stat_proto_exp3_histogram/20_13_6_4_/ \
#     --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_5/stat_proto_exp3_histogram/20_13_6_4_/ \
#     --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_5/multiclass_stat_proto_exp3_histogram/20_13_6_4_/ \
#     --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_5/multiclass_stat_proto_exp3_histogram/20_13_6_4_/ \
#     --bin_score_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_5/agg_net_stat_proto_exp3_histogram/20_13_6_4_/ \
#     --bin_score_modality_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_5/agg_net_stat_proto_exp3_histogram/20_13_6_4_/ \
#     --multi_score_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_5/multiclass_agg_net_stat_proto_exp3_histogram/20_13_6_4_/ \
#     --multi_score_modality_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_5/multiclass_agg_net_stat_proto_exp3_histogram/20_13_6_4_/

# # Multiclass Evaluation 4: Spectral Prototypes
# echo ""
# echo "Eval Multiclass AggNet Exp 4: Spectral Prototypes"
python train_federated_agg_net_eval.py \
    --clients "$CLIENTS" \
    --method FedAvg \
    --csv_path $CSV_PATH \
    --num_rounds $NUM_ROUNDS \
    --img_size "$IMG_SIZE" \
    --batch_size $BATCH_SIZE \
    --num_workers $NUM_WORKERS \
    --temperature 0.07 \
    --patience 20 \
    --starting_lr 1e-3 \
    --gpu 0 \
    --task multiclass \
    --bin_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_5/stat_proto_exp4_spectral/20_13_6_4_/ \
    --bin_modality_pretrained_dir ${BASE_PATH}/cnet_binary_personalization/exp_5/stat_proto_exp4_spectral/20_13_6_4_/ \
    --multi_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_5/multiclass_stat_proto_exp4_spectral/20_13_6_4_/ \
    --multi_modality_pretrained_dir ${BASE_PATH}/cnet_multi_personalization/exp_5/multiclass_stat_proto_exp4_spectral/20_13_6_4_/ \
    --bin_score_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_5/agg_net_stat_proto_exp4_spectral/20_13_6_4_/ \
    --bin_score_modality_pretrained_dir ${BASE_PATH}/agg_net_binary_personalization/exp_5/agg_net_stat_proto_exp4_spectral/20_13_6_4_/ \
    --multi_score_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_5/multiclass_agg_net_stat_proto_exp4_spectral/20_13_6_4_/ \
    --multi_score_modality_pretrained_dir ${BASE_PATH}/agg_net_multi_personalization/exp_5/multiclass_agg_net_stat_proto_exp4_spectral/20_13_6_4_/

# # # Multiclass Evaluation 5: All Statistical Prototypes