#!/bin/bash

# Aggregation Network with Modality Alignment Experiments
# Trains aggregation network + local modality models with alignment
# Uses pretrained models from previous experiments (exp_1, exp_2, exp_3)

# GPU=0
# CSV_PATH="all_data_cleaned_with_splits.csv"
# CLIENTS="[4,6,13,20]"
# NUM_ROUNDS=100
# BATCH_SIZE=128
# IMG_SIZE="[224]"
# BASE_SAVE_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2"

# # Pretrained model directories (from previous experiments)
# # NOTE: Update these paths to match your actual pretrained model locations
# BIN_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/"
# BIN_MODALITY_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/"

# MULTI_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multiclass_personalization/exp_2/20_13_6_4_"
# MULTI_MODALITY_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multiclass_personalization/exp_2/20_13_6_4_"

# BIN_SCORE_PRETRAINED_DIR="/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_3/20_13_6_4_"
# BIN_SCORE_MODALITY_PRETRAINED_DIR="/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_3/20_13_6_4_"

# echo "============================================================"
# echo "Aggregation Network with Modality Alignment Experiments"
# echo "============================================================"
# echo ""
# echo "NOTE: Make sure pretrained models exist at specified paths!"
# echo ""

# # ============================================================
# # BINARY TASK EXPERIMENTS
# # ============================================================

# echo ""
# echo "============================================================"
# echo "BINARY TASK EXPERIMENTS"
# echo "============================================================"
# echo ""

# # Experiment 1: Binary - Statistics-based alignment
# echo "================================================"
# echo "Experiment 1: Binary Task - Statistics Alignment"
# echo "================================================"
# python train_federated_agg_net_with_modality_alignment.py \
#     --csv_path $CSV_PATH \
#     --clients "$CLIENTS" \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size "$IMG_SIZE" \
#     --gpu $GPU \
#     --task binary \
#     --save_dir "${BASE_SAVE_DIR}/binary_statistics/" \
#     --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_stats/" \
#     --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_stats/" \
#     --alignment_type statistics \
#     --alignment_weight 0.1 \
#     --starting_lr 1e-3 \
#     --patience 20

# echo ""
# echo "Experiment 1 completed!"
# echo ""
# sleep 5

# # Experiment 2: Binary - Prototype-based alignment
# echo "================================================"
# echo "Experiment 2: Binary Task - Prototype Alignment"
# echo "================================================"
# python train_federated_agg_net_with_modality_alignment.py \
#     --csv_path $CSV_PATH \
#     --clients "$CLIENTS" \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size "$IMG_SIZE" \
#     --gpu $GPU \
#     --task binary \
#     --save_dir "${BASE_SAVE_DIR}/binary_prototypes/" \
#     --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_proto/" \
#     --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_proto/" \
#     --alignment_type prototypes \
#     --alignment_weight 0.1 \
#     --starting_lr 1e-3 \
#     --patience 20

# echo ""
# echo "Experiment 2 completed!"
# echo ""
sleep 5

# # Experiment 3: Binary - Combined alignment (RECOMMENDED)
# echo "================================================"
# echo "Experiment 3: Binary Task - Combined Alignment (RECOMMENDED)"
# echo "================================================"
# python train_federated_agg_net_with_modality_alignment.py \
#     --csv_path $CSV_PATH \
#     --clients "$CLIENTS" \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size "$IMG_SIZE" \
#     --gpu $GPU \
#     --task binary \
#     --save_dir "${BASE_SAVE_DIR}/binary_combined/" \
#     --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_combined/" \
#     --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_combined/" \
#     --alignment_type combined \
#     --alignment_weight 0.1 \
#     --starting_lr 1e-3 \
#     --patience 20

# echo ""
# echo "Experiment 3 completed!"
# echo ""
# sleep 5

# # Experiment 4: Binary - Baseline (no alignment)
# echo "================================================"
# echo "Experiment 4: Binary Task - Baseline (no alignment)"
# echo "================================================"
# python train_federated_cnet_erd_binaryagg_net_client_specific_pretrained_optimized.py \
#     --csv_path $CSV_PATH \
#     --clients "$CLIENTS" \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size "$IMG_SIZE" \
#     --gpu $GPU \
#     --task binary \
#     --save_dir "${BASE_SAVE_DIR}/binary_weighted_combined/" \
#     --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_combined_w05/" \
#     --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_combined_w05/" \
#     --starting_lr 1e-3 \
#     --alignment_type combined \
#     --alignment_weight 0.5 \
#     --patience 20

# echo ""
# echo "Experiment 4 (Baseline) completed!"
# echo ""
# sleep 5

# ============================================================
# MULTICLASS TASK EXPERIMENTS
# ============================================================
GPU=0
CSV_PATH="all_data_cleaned_with_splits.csv"
CLIENTS="[4,6,13,20]"
NUM_ROUNDS=100
BATCH_SIZE=128
IMG_SIZE="[224]"
BASE_SAVE_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2"

# Pretrained model directories (from previous experiments)
# NOTE: Update these paths to match your actual pretrained model locations
BIN_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/"
BIN_MODALITY_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/"

MULTI_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/"
MULTI_MODALITY_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/"

BIN_SCORE_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/"
BIN_SCORE_MODALITY_PRETRAINED_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/"

# echo ""
# echo "============================================================"
# echo "MULTICLASS TASK EXPERIMENTS"
# echo "============================================================"
# echo ""

# # Experiment 5: Multiclass - Statistics-based alignment
echo "================================================"
echo "Experiment 5: Multiclass Task - Statistics Alignment"
echo "================================================"
python train_federated_agg_net_with_modality_alignment.py \
    --csv_path $CSV_PATH \
    --clients "$CLIENTS" \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size "$IMG_SIZE" \
    --gpu $GPU \
    --task multiclass \
    --save_dir "${BASE_SAVE_DIR}/multiclass_statistics/" \
    --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_stats/" \
    --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_stats/" \
    --multi_pretrained_dir "${MULTI_PRETRAINED_DIR}statistics/" \
    --multi_modality_pretrained_dir "${MULTI_MODALITY_PRETRAINED_DIR}statistics/" \
    --bin_score_model_pretrained_dir "${BIN_SCORE_PRETRAINED_DIR}binary_statistics/" \
    --bin_score_modality_pretrained_dir "${BIN_SCORE_MODALITY_PRETRAINED_DIR}binary_statistics/" \
    --alignment_type statistics \
    --alignment_weight 0.1 \
    --starting_lr 1e-3 \
    --patience 20 \
    --checkpoint 5

echo ""
echo "Experiment 5 completed!"
echo ""
sleep 5

# Experiment 6: Multiclass - Prototype-based alignment
echo "================================================"
echo "Experiment 6: Multiclass Task - Prototype Alignment"
echo "================================================"
python train_federated_agg_net_with_modality_alignment.py \
    --csv_path $CSV_PATH \
    --clients "$CLIENTS" \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size "$IMG_SIZE" \
    --gpu $GPU \
    --task multiclass \
    --save_dir "${BASE_SAVE_DIR}/multiclass_prototypes/" \
    --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_proto/" \
    --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_proto/" \
    --multi_pretrained_dir "${MULTI_PRETRAINED_DIR}prototypes/" \
    --multi_modality_pretrained_dir "${MULTI_MODALITY_PRETRAINED_DIR}prototypes/" \
    --bin_score_model_pretrained_dir "${BIN_SCORE_PRETRAINED_DIR}binary_prototypes/" \
    --bin_score_modality_pretrained_dir "${BIN_SCORE_MODALITY_PRETRAINED_DIR}binary_prototypes/" \
    --alignment_type prototypes \
    --alignment_weight 0.1 \
    --starting_lr 1e-3 \
    --patience 20

echo ""
echo "Experiment 6 completed!"
echo ""
sleep 5

# Experiment 7: Multiclass - Combined alignment (RECOMMENDED)
# echo "================================================"
# echo "Experiment 7: Multiclass Task - Combined Alignment (RECOMMENDED)"
# echo "================================================"
# python train_federated_agg_net_with_modality_alignment.py \
#     --csv_path $CSV_PATH \
#     --clients "$CLIENTS" \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size "$IMG_SIZE" \
#     --gpu $GPU \
#     --task multiclass \
#     --save_dir "${BASE_SAVE_DIR}/multiclass_combined/" \
#     --bin_pretrained_dir "${BIN_PRETRAINED_DIR}modality_alignment_combined/" \
#     --bin_modality_pretrained_dir "${BIN_MODALITY_PRETRAINED_DIR}modality_alignment_combined/" \
#     --multi_pretrained_dir "${MULTI_PRETRAINED_DIR}combined/" \
#     --multi_modality_pretrained_dir "${MULTI_MODALITY_PRETRAINED_DIR}combined/" \
#     --bin_score_model_pretrained_dir "${BIN_SCORE_PRETRAINED_DIR}binary_combined/" \
#     --bin_score_modality_pretrained_dir "${BIN_SCORE_MODALITY_PRETRAINED_DIR}binary_combined/" \
#     --alignment_type combined \
#     --alignment_weight 0.1 \
#     --starting_lr 1e-3 \
#     --patience 20

# echo ""
# echo "Experiment 7 completed!"
# echo ""
# sleep 5

# # Experiment 8: Multiclass - Baseline (no alignment)
# # echo "================================================"
# # echo "Experiment 8: Multiclass Task - Baseline (no alignment)"
# # echo "================================================"
# # python train_federated_cnet_erd_binaryagg_net_client_specific_pretrained_optimized.py \
# #     --csv_path $CSV_PATH \
# #     --clients "$CLIENTS" \
# #     --num_rounds $NUM_ROUNDS \
# #     --batch_size $BATCH_SIZE \
# #     --img_size "$IMG_SIZE" \
# #     --gpu $GPU \
# #     --task multiclass \
# #     --save_dir "${BASE_SAVE_DIR}/multiclass_baseline/" \
# #     --bin_pretrained_dir "$BIN_PRETRAINED_DIR" \
# #     --bin_modality_pretrained_dir "$BIN_MODALITY_PRETRAINED_DIR" \
# #     --multi_pretrained_dir "$MULTI_PRETRAINED_DIR" \
# #     --multi_modality_pretrained_dir "$MULTI_MODALITY_PRETRAINED_DIR" \
# #     --bin_score_model_pretrained_dir "$BIN_SCORE_PRETRAINED_DIR" \
# #     --bin_score_modality_pretrained_dir "$BIN_SCORE_MODALITY_PRETRAINED_DIR" \
# #     --starting_lr 1e-3 \
# #     --patience 20

# # echo ""
# # echo "Experiment 8 (Baseline) completed!"
# # echo ""

# # ============================================================
# # SUMMARY
# # ============================================================

# echo ""
# echo "============================================================"
# echo "All aggregation network experiments completed!"
# echo "============================================================"
# echo ""
# echo "Results saved in: $BASE_SAVE_DIR"
# echo ""
# echo "Experiments run:"
# echo "  Binary Task:"
# echo "    1. Statistics alignment"
# echo "    2. Prototype alignment"
# echo "    3. Combined alignment (recommended)"
# echo "    4. Baseline (no alignment)"
# echo ""
# echo "  Multiclass Task:"
# echo "    5. Statistics alignment"
# echo "    6. Prototype alignment"
# echo "    7. Combined alignment (recommended)"
# echo "    8. Baseline (no alignment)"
# echo ""
# echo "To compare results, check the config.json and checkpoint files"
# echo "in each experiment folder."
# echo ""
