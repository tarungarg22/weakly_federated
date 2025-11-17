#!/bin/bash

# Multiclass Modality Alignment Experiments
# Task: Predict tumor core (necrosis + enhancing) and edema
# Clients: 4 (flair), 6 (flair+t1ce), 13 (t1ce+t2), 20 (flair+t2)

GPU=1
CSV_PATH="/home/tarun/weakly_federated/all_data_cleaned_with_splits.csv"
CLIENTS="[4,6,13,20]"
NUM_ROUNDS=100
NUM_WORKERS=2
BATCH_SIZE=128
IMG_SIZE="[224]"
BASE_SAVE_DIR="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass"

echo "Starting Multiclass Modality Alignment Experiments..."
echo "Task: Multiclass (2 classes: core, edema)"
echo "Clients: 4, 6, 13, 20"
echo ""

# # Experiment 1: Statistics-based alignment (lightweight, privacy-preserving)
echo "================================================"
echo "Experiment 1: Statistics-based alignment"
echo "================================================"
python train_federated_multiclass_with_modality_alignment.py \
    --csv_path $CSV_PATH \
    --clients "$CLIENTS" \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size "$IMG_SIZE" \
    --gpu $GPU \
    --num_workers $NUM_WORKERS \
    --save_dir "${BASE_SAVE_DIR}/statistics/" \
    --alignment_type statistics \
    --alignment_weight 0.1 \
    --starting_lr 1e-3 \
    --patience 20

echo ""
echo "Experiment 1 completed!"
echo ""
sleep 5

# Experiment 2: Prototype-based alignment (more expressive)
echo "================================================"
echo "Experiment 2: Prototype-based alignment"
echo "================================================"
python train_federated_multiclass_with_modality_alignment.py \
    --csv_path $CSV_PATH \
    --clients "$CLIENTS" \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size "$IMG_SIZE" \
    --gpu $GPU \
    --num_workers $NUM_WORKERS \
    --save_dir "${BASE_SAVE_DIR}/prototypes/" \
    --alignment_type prototypes \
    --alignment_weight 0.1 \
    --starting_lr 1e-3 \
    --patience 20

echo ""
echo "Experiment 2 completed!"
echo ""
sleep 5

# Experiment 3: Combined alignment (statistics + prototypes + normalization) - RECOMMENDED
echo "================================================"
echo "Experiment 3: Combined alignment (RECOMMENDED)"
echo "================================================"
python train_federated_multiclass_with_modality_alignment.py \
    --csv_path $CSV_PATH \
    --clients "$CLIENTS" \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size "$IMG_SIZE" \
    --gpu $GPU \
    --num_workers $NUM_WORKERS \
    --save_dir "${BASE_SAVE_DIR}/combined/" \
    --alignment_type combined \
    --alignment_weight 0.1 \
    --starting_lr 1e-3 \
    --patience 20

echo ""
echo "Experiment 3 completed!"
echo ""
sleep 5

# Experiment 4: Combined with higher alignment weight (stronger alignment)
echo "================================================"
echo "Experiment 4: Combined (stronger alignment)"
echo "================================================"
python train_federated_multiclass_with_modality_alignment.py \
    --csv_path $CSV_PATH \
    --clients "$CLIENTS" \
    --num_rounds $NUM_ROUNDS \
    --batch_size $BATCH_SIZE \
    --img_size "$IMG_SIZE" \
    --gpu $GPU \
    --num_workers $NUM_WORKERS \
    --save_dir "${BASE_SAVE_DIR}/combined_strong/" \
    --alignment_type combined \
    --alignment_weight 0.5 \
    --starting_lr 1e-3 \
    --patience 20 \

echo ""
echo "Experiment 4 completed!"
echo ""

# Baseline: No alignment (run the original train_federated_cnet_2nd.py)
# echo "================================================"
# echo "Experiment 5: Baseline (no alignment)"
# echo "================================================"
# python train_federated_cnet_2nd.py \
#     --csv_path $CSV_PATH \
#     --clients "$CLIENTS" \
#     --num_rounds $NUM_ROUNDS \
#     --batch_size $BATCH_SIZE \
#     --img_size "$IMG_SIZE" \
#     --gpu $GPU \
#     --save_dir "${BASE_SAVE_DIR}/baseline/" \
#     --starting_lr 1e-3 \
#     --patience 20

# echo ""
# echo "Experiment 5 (Baseline) completed!"
echo ""

echo "================================================"
echo "All multiclass experiments completed!"
echo "================================================"
echo ""
echo "Results saved in: $BASE_SAVE_DIR"
echo ""
echo "To compare results, check the config.json files in each experiment folder."
echo ""
