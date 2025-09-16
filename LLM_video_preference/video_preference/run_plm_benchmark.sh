#!/bin/bash

python3 run_plm_benchmark.py \
    --duration 5 \
    --monitor-interval 0.2 \
    --num-requests 100 \
    --model-path '/root/autodl-tmp/NetLLM/video_preference/data/ft_plms/llama_base_low_rank/freeze_plm_False/epochs_50_lr_4e-05_rank_32_ts_1755762578.253749/best_model' \
    --plm-path '/root/autodl-tmp/NetLLM/downloaded_plms/llama/base' \
    --plm-type llama \
    --device cuda:0 \
    --rank 32 \
    --his-window 3 \
    --fut-window 3 \
    --video-len 10 \
    --loss-func bce