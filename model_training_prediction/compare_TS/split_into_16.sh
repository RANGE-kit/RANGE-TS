#!/bin/bash

# --- CONFIGURATION ---
SRC_DIR="TSguess_dataset_OCN"          # Folder containing all .xyz files
OUT_BASE="TSguess_dataset_split_OCN"   # Parent folder where batch_00 .. batch_15 will be created
NUM_CHUNKS=16
ACTION="cp"                        # Use "cp" to copy safely (or "mv" to move instead)

# Create output base and 16 subfolders (batch_00 to batch_15)
mkdir -p "$OUT_BASE"
for i in $(seq -f "%02g" 0 $((NUM_CHUNKS - 1))); do
    mkdir -p "$OUT_BASE/batch_$i"
done

# Gather all .xyz files sorted cleanly
mapfile -d '' files < <(find "$SRC_DIR" -maxdepth 1 -type f -name "*.xyz" -print0 | sort -z)
total=${#files[@]}

if [ "$total" -eq 0 ]; then
    echo "No .xyz files found in '$SRC_DIR'."
    exit 1
fi

echo "Distributing $total files into $NUM_CHUNKS subfolders under '$OUT_BASE' (mode: $ACTION)..."

# Round-robin assignment ensures every subfolder gets almost the exact same count
for idx in "${!files[@]}"; do
    chunk_id=$(printf "%02d" $((idx % NUM_CHUNKS)))
    $ACTION "${files[$idx]}" "$OUT_BASE/batch_$chunk_id/"
done

# Print verification summary
echo "Done! File counts per subfolder:"
for i in $(seq -f "%02g" 0 $((NUM_CHUNKS - 1))); do
    count=$(find "$OUT_BASE/batch_$i" -maxdepth 1 -type f -name "*.xyz" | wc -l)
    echo "  $OUT_BASE/batch_$i : $count files"
done

