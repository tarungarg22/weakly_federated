#!/bin/bash

# echo "Generating dataset..."
# python generate_dataset.py --input_dir ../MICCAI_BraTS2020_TrainingData --output_dir ../TrainingData_2d_images

# echo "Pretraining CLNet..."
# python pretrain_clnet.py --project_path "multi_cam_project" --record_path "pretrain_record" --modality "flair_t1ce_t2" --binary_epochs 100 --multiclass_epochs 50 --batch_size 155 --learning_rate 1e-3 --img_size 224 --gpu_ids 0 --dataset_type "brats"

# echo "Training CNet..."
# python train_cnet.py --project_path "multi_cam_project" --record_path "train_record" --modality "flair_t1ce_t2" --binary_epochs 50 --multiclass_epochs 50 --batch_size 155 --learning_rate 5e-4 --img_size 224 --gpu_ids 0 --dataset_type "brats"

# echo "Training AggNet..."
# python train_aggnet.py --project_path "multi_cam_project" --record_path "agg_train_record" --modality "flair_t1ce_t2" --epochs 50 --batch_size 156 --learning_rate 1e-3 --img_size 224 --gpu_ids 0 1 --dataset_type "brats"

# echo "Running DesignCAM Evaluation..."
# python run_design_cam.py --project_path "multi_cam_project" --record_path "agg_eval_record" --modality flair_t1ce_t2 --gpu_ids 0 --dataset_type "brats"

# echo "Pipeline execution completed."
# python /home/Tarun/weak_fed/vivek_code/train_federated_clnet.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[3,5,11,15,16]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0
# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_2nd_binary.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[3,5,11,15,16]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_binary/ --modality "flair_t1ce_t2"
# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_2nd.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[3,5,11,15,16]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 2 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd/ --modality "flair_t1ce_t2" --checkpoint 44

# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_erd_binaryagg_net.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[3,5,11,15,16]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --task multiclass --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_multi/ --modality "flair_t1ce_t2" --binary_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_binary/16_15_11_5_3_/_client_global_best.pth --task multiclass --bin_score_model_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_binary/16_15_11_5_3_/_client_global_best.pth  --multi_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd/16_15_11_5_3_/_client_global_best.pth
# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_erd_binaryagg_net.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[3,5,11,15,16]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --task binary --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_multi/ --modality "flair_t1ce_t2" --binary_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_binary/16_15_11_5_3_/_client_global_best.pth --task multiclass --multi_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_binary/16_15_11_5_3_/_client_global_best.pth
# python /home/Tarun/weak_fed/vivek_code/train_federated_agg_net_eval.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[3,5,11,15,16]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --task multiclass
# python /home/Tarun/weak_fed/vivek_code/train_federated_agg_net_eval.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[4,6,13,20,21]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --task multiclass

# python /home/Tarun/weak_fed/personalized_models/train_federated_cnet_2nd_binary.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[4,6,13,20]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_1/

# python train_federated_cnet_2nd.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[4,6,13,20]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0  --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_1/ 

# python train_federated_cnet_erd_binaryagg_net_client_specific_pretrained_optimized.py \
#   --clients "[4,6,13,20]" \
#   --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv \
#   --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0 \
#   --task "multiclass" \
#   --bin_pretrained_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_1/20_13_6_4_/" \
#   --bin_modality_pretrained_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_1/20_13_6_4_/" \
#   --multi_pretrained_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_1/20_13_6_4_/" \
#   --multi_modality_pretrained_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_1/20_13_6_4_/" \
#   --bin_score_model_pretrained_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_multi/20_13_6_4_/" \
#   --bin_score_modality_pretrained_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_multi/20_13_6_4_/" \
#   --save_dir "/mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/aggnet_multi_personalization/exp_1/"

# python train_federated_agg_net_eval.py\
#   --clients "[4,6,13,20]" \
#   --method FedAvg --csv_path all_data_cleaned_with_splits.csv \
#   --num_rounds 100 --img_size "[224]" --batch_size 32 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0 \
#   --task "multiclass" \
#   --bin_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/modality_alignment_stats/20_13_6_4_/" \
#   --bin_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/modality_alignment_stats/20_13_6_4_/" \
#   --multi_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/statistics/20_13_6_4_/" \
#   --multi_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/statistics/20_13_6_4_/" \
#   --bin_score_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/binary_statistics/20_13_6_4_/" \
#   --bin_score_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/binary_statistics/20_13_6_4_/" \
#   --multi_score_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2/multiclass_statistics/20_13_6_4_/" \
#   --multi_score_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2/multiclass_statistics/20_13_6_4_/"


# python train_federated_agg_net_eval.py\
#   --clients "[4,6,13,20]" \
#   --method FedAvg --csv_path all_data_cleaned_with_splits.csv \
#   --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0 \
#   --task "multiclass" \
#   --bin_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/modality_alignment_combined/20_13_6_4_/" \
#   --bin_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/modality_alignment_combined/20_13_6_4_/" \
#   --multi_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/combined/20_13_6_4_/" \
#   --multi_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/combined/20_13_6_4_/" \
#   --bin_score_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/binary_combined/20_13_6_4_/" \
#   --bin_score_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/binary_combined/20_13_6_4_/" \
#   --multi_score_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2/multiclass_combined/20_13_6_4_/" \
#   --multi_score_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2/multiclass_combined/20_13_6_4_/"

# python train_federated_agg_net_eval.py\
#   --clients "[4,6,13,20]" \
#   --method FedAvg --csv_path all_data_cleaned_with_splits.csv \
#   --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 0 \
#   --task "multiclass" \
#   --bin_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/modality_alignment_proto/20_13_6_4_/" \
#   --bin_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_binary_personalization/exp_2/modality_alignment_proto/20_13_6_4_/" \
#   --multi_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/prototypes/20_13_6_4_/" \
#   --multi_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/cnet_multi_personalization/exp_2/modality_alignment_experiments_multiclass/prototypes/20_13_6_4_/" \
#   --bin_score_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/binary_prototypes/20_13_6_4_/" \
#   --bin_score_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_binary_personalization/exp_2/binary_prototypes/20_13_6_4_/" \
#   --multi_score_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2/multiclass_prototypes/20_13_6_4_/" \
#   --multi_score_modality_pretrained_dir "/mnt/a4ef64ea-1b6b-4423-b1d2-4794d2e97289/tarun/fets_weakly_federated/model_weights/fedavg/agg_net_multiclass_personalization/exp_2/multiclass_prototypes/20_13_6_4_/"



