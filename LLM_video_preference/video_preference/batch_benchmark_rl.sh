#!/bin/bash

python3 batch_benchmark.py \
    --model-type rl \
    --batch-size 500 \
    --runs 3 \
    --monitor-interval 0.1 \
    --device cuda:0 \
    --rl-model-path '/root/autodl-tmp/NetLLM/video_preference/video_feature/32_model_state_dict_best.pth' \
    --rl-frame-path '/root/autodl-tmp/NetLLM/video_preference/out_frame'