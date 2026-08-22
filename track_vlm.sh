#!/bin/bash

set -euo pipefail

input_root="/data/data_4t/carla_video/src_video"
model_names=(
    # "llava"
    # "qwen3.5:9b"
    "llava-llama3:8b"
    # "minicpm-v4.5:8b"
    # "blaifa/InternVL3_5:8b"
    # "gemma3:12b"
)

for model_name in "${model_names[@]}"; do
    model_tag="$(printf '%s' "$model_name" | tr '/:' '__')"
    tracked_root="/data/data_4t/carla_video/carla_video_tracked_${model_tag}"
    bbx_file="/home/tianmu/gitroot/SeeUnsafe/bbx_file_${model_tag}.csv"
    index_file="/home/tianmu/gitroot/SeeUnsafe/index_file_${model_tag}.csv"
    answer_file="/home/tianmu/gitroot/SeeUnsafe/answer_${model_tag}.txt"

    mkdir -p "$tracked_root"
    : > "$answer_file"

    find "$input_root" -maxdepth 1 -type f \( \
        -iname "*.mp4" -o \
        -iname "*.mov" \) | while IFS= read -r input_video; do
        relative_path="${input_video#"$input_root"/}"
        relative_dir="$(dirname "$relative_path")"
        filename="$(basename "$input_video")"
        stem="${filename%.*}"
        ext="${filename##*.}"

        output_dir="$tracked_root/$relative_dir"
        tracked_video="$output_dir/${stem}_track.${ext}"

        mkdir -p "$output_dir"

        python track_objects.py \
            --input "$input_video" \
            --output "$tracked_video" \
            --num_key_frames 9 \
            --model_name "$model_name" \
            --bbx_file "$bbx_file" \
            --index_file "$index_file"

        frame_list=$(python -c 'import csv, sys
input_path, index_path = sys.argv[1], sys.argv[2]
matches = []
with open(index_path, newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if row and row[0] == input_path and len(row) > 1:
            matches.append(row[1])
print(matches[-1] if matches else "")' "$input_video" "$index_file")

        if [ -z "$frame_list" ]; then
            echo "No key frame list found for $input_video in $index_file"
            continue
        fi

        python vlm.py \
            --input "$tracked_video" \
            --list "$frame_list" \
            --output "$answer_file" \
            --model_name "$model_name"
    done
done
