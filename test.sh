#!/usr/bin/env bash





BASE_DIR="./logs/refcoco_weakmcn_vits/weakmcn/seed_123456"




for dir in "$BASE_DIR"/*; do
    if [ -d "$dir" ]; then
        echo "Traversing directory: $dir"


        checkpoint_dir="$dir/ckpt"
        checkpoint="$checkpoint_dir/det_best.pth"



        if [ -d "$checkpoint_dir" ] && [ -f "$checkpoint" ]; then
            echo "Found checkpoint file: $checkpoint"

            python test.py --config config/refcoco_tuning_v2.yaml --eval-weights "$checkpoint"
        fi
    fi
done

