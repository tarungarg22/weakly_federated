# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_2nd_binary.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[4,6,13,20,21]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 4 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 1  --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_binary_flair_only/ --modality "flair_only" --checkpoint 10 
# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_2nd.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[4,6,13,20,21]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 2 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 1  --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_flair_only/ --modality "flair_only" --checkpoint 73

# python /home/Tarun/weak_fed/vivek_code/train_federated_cnet_erd_binaryagg_net.py --method FedAvg --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv --clients "[4,6,13,20,21]" --num_rounds 100 --img_size "[224]" --batch_size 128 --num_workers 2 --temperature 0.07 --patience 20 --starting_lr 1e-3 --gpu 1  --task multiclass --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_multi_flair_only/ --modality "flair_only" --binary_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_binary_flair_only/21_20_13_6_4_/_client_global_best.pth --bin_score_model_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_agg_net_binary_flair_only/21_20_13_6_4_/_client_global_best.pth --multi_pretrained_path /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/vivek_cnet_2nd_flair_only/21_20_13_6_4_/_client_global_best.pth

python train_federated_cnet_erd_binaryagg_net_with_pretrained_modality.py \
    --method FedAvg \
    --csv_path /home/Tarun/weak_fed/dataloders/all_data_cleaned_with_splits.csv \
    --clients "[4,6,13,20]" \
    --num_rounds 100 \
    --img_size "[224]" \
    --batch_size 128 \
    --patience 20 --starting_lr 1e-3 \
    --num_workers 2 \
    --gpu 0 \
    --task binary \
    --save_dir /mnt/d1bdf387-8fd2-4f57-8c8a-eba9ef0baff6/tarun/fets_weakly_federated/model_weights/fedavg/personalized_agg_net_binary/exp1/ \
    --binary_pretrained_path /path/to/binary_classifier.pth \
    --bin_modality_pretrained_path /path/to/binary_modality_round_100_client_4.pth \
    --multi_pretrained_path /path/to/multi_classifier.pth \
    --multi_modality_pretrained_path /path/to/multi_modality_round_100_client_4.pth \
    --bin_score_model_pretrained_path /path/to/bin_score_model.pth \
    --bin_score_modality_pretrained_path /path/to/bin_score_modality_round_100_client_4.pth