CSV_PATH="all_data_cleaned_with_splits.csv"
NUM_ROUNDS=100
EPOCHS=5
BATCH_SIZE=128
IMG_SIZE=224
NUM_WORKERS=4
LEARNING_RATE=1e-3
CLIENTS="4,6,13,20"
DEVICE_GPU0="cuda:0"
DEVICE_GPU1="cuda:1"
NUM_CLASSES=2


# Base path for pretrained models
BASE_PATH="/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg"

echo "=========================================="
echo "Aggregation Network Statistical Prototype Experiments"
echo "=========================================="
echo "Base Path: $BASE_PATH"
echo "=========================================="

# Create logs directory if it doesn't exist
LOG_DIR="/home/tarun/weakly_federated/nohups/exp_6"

nohup bash -c '
    echo ""
    echo "=========================================="
    echo "GPU 0 - Experiment 2 completed! Starting Experiment 3: Histogram Prototypes"
    echo "Time: $(date)"
    echo "=========================================="
    python train_federated_with_statistical_prototypes_updated.py \
        --clients '"$CLIENTS"' \
        --num_rounds '"$NUM_ROUNDS"' \
        --epochs '"$EPOCHS"' \
        --batch_size '"$BATCH_SIZE"' \
        --img_size '"$IMG_SIZE"' \
        --num_workers '"$NUM_WORKERS"' \
        --csv_path '"$CSV_PATH"' \
        --learning_rate '"$LEARNING_RATE"' \
        --save_dir '"${BASE_PATH}"'/cnet_binary_personalization/exp_6/cnet_stat_proto_exp3_histogram/ \
        --device '"$DEVICE_GPU0"' \
        --alignment_type histogram \
        --alignment_weight 0.1 \
        --cosine_agg_method layer_wise \
        --cosine_start_round 12

    echo "=========================================="
    echo "GPU 1 - Starting Experiment 4: Spectral Prototypes"
    echo "Time: $(date)"
    echo "=========================================="
    python train_federated_with_statistical_prototypes_updated.py \
        --clients '"$CLIENTS"' \
        --num_rounds '"$NUM_ROUNDS"' \
        --epochs '"$EPOCHS"' \
        --batch_size '"$BATCH_SIZE"' \
        --img_size '"$IMG_SIZE"' \
        --num_workers '"$NUM_WORKERS"' \
        --csv_path '"$CSV_PATH"' \
        --learning_rate '"$LEARNING_RATE"' \
        --save_dir '"${BASE_PATH}"'/cnet_binary_personalization/exp_6/cnet_stat_proto_exp4_spectral/ \
        --device '"$DEVICE_GPU0"' \
        --alignment_type spectral \
        --alignment_weight 0.1 \
        --cosine_agg_method layer_wise \
        --cosine_start_round 12
    echo ""
    echo "=========================================="
    echo "GPU 0 - Experiment 4 completed! Starting Experiment 5: All Statistical Prototypes"
    echo "Time: $(date)"
    echo "=========================================="
    python train_federated_with_statistical_prototypes_updated.py \
        --clients '"$CLIENTS"' \
        --num_rounds '"$NUM_ROUNDS"' \
        --epochs '"$EPOCHS"' \
        --batch_size '"$BATCH_SIZE"' \
        --img_size '"$IMG_SIZE"' \
        --num_workers '"$NUM_WORKERS"' \
        --csv_path '"$CSV_PATH"' \
        --learning_rate '"$LEARNING_RATE"' \
        --save_dir '"${BASE_PATH}"'/cnet_binary_personalization/exp_6/cnet_stat_proto_exp5_all_stats/ \
        --device '"$DEVICE_GPU0"' \
        --alignment_type all_stats \
        --alignment_weight 0.1 \
        --cosine_agg_method layer_wise \
        --cosine_start_round 12
    echo ""
    echo "=========================================="
    echo "GPU 0 - All experiments completed!"
    echo "Time: $(date)"
    echo "=========================================="
' > ${LOG_DIR}/cnet_binary.log 2>&1 &

GPU0_PID=$!
echo "GPU 0 process started with PID: $GPU0_PID"

# ============================================
# GPU 1: Experiments 4-5 (sequential, in background with nohup)

# ============================================

echo "starting GPU 1 experiments after staggered delay..."

nohup bash -c '
    echo ""
    echo "=========================================="
    echo "GPU 1 - Starting Experiment 3: Histogram Prototypes"
    echo "Time: $(date)"
    echo "=========================================="
    python train_federated_multiclass_with_statistical_prototypes_updated.py \
        --clients '"$CLIENTS"' \
        --num_rounds '"$NUM_ROUNDS"' \
        --batch_size '"$BATCH_SIZE"' \
        --img_size '"$IMG_SIZE"' \
        --num_workers '"$NUM_WORKERS"' \
        --csv_path '"$CSV_PATH"' \
        --learning_rate '"$LEARNING_RATE"' \
        --save_dir '"${BASE_PATH}"'/cnet_multi_personalization/exp_6/multiclass_stat_proto_exp3_histogram/ \
        --device '"$DEVICE_GPU1"' \
        --alignment_type histogram \
        --alignment_weight 0.1 \
        --cosine_agg_method layer_wise \
        --cosine_start_round 12

    echo "=========================================="
    echo "GPU 1 - Starting Experiment 4: Spectral Prototypes"
    echo "Time: $(date)"
    echo "=========================================="
    python train_federated_multiclass_with_statistical_prototypes_updated.py \
        --clients '"$CLIENTS"' \
        --num_rounds '"$NUM_ROUNDS"' \
        --batch_size '"$BATCH_SIZE"' \
        --img_size '"$IMG_SIZE"' \
        --num_workers '"$NUM_WORKERS"' \
        --csv_path '"$CSV_PATH"' \
        --learning_rate '"$LEARNING_RATE"' \
        --save_dir '"${BASE_PATH}"'/cnet_multi_personalization/exp_6/multiclass_stat_proto_exp4_spectral/ \
        --device '"$DEVICE_GPU1"' \
        --alignment_type spectral \
        --alignment_weight 0.1 \
        --cosine_agg_method layer_wise \
        --cosine_start_round 12

    echo ""
    echo "=========================================="
    echo "GPU 1 - Experiment 4 completed! Starting Experiment 5: All Statistical Prototypes"
    echo "Time: $(date)"
    echo "=========================================="
    python train_federated_multiclass_with_statistical_prototypes_updated.py \
        --clients '"$CLIENTS"' \
        --num_rounds '"$NUM_ROUNDS"' \
        --batch_size '"$BATCH_SIZE"' \
        --img_size '"$IMG_SIZE"' \
        --num_workers '"$NUM_WORKERS"' \
        --csv_path '"$CSV_PATH"' \
        --learning_rate '"$LEARNING_RATE"' \
        --save_dir '"${BASE_PATH}"'/cnet_multi_personalization/exp_6/multiclass_stat_proto_exp5_all_stats/ \
        --device '"$DEVICE_GPU1"' \
        --alignment_type all_stats \
        --alignment_weight 0.1 \
        --cosine_agg_method layer_wise \    
        --cosine_start_round 12 
    echo ""
    echo "=========================================="
    echo "GPU 1 - All experiments completed!"
    echo "Time: $(date)"
    echo "=========================================="
' > ${LOG_DIR}/cnet_multiclass.log 2>&1 &