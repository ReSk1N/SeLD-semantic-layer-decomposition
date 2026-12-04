#!/bin/bash

# ==============================================================================
# SeLD (Semantic Layer Decomposition) End-to-End Inference Pipeline
# Usage: bash scripts/run_pipeline.sh <input_image_dir> <final_output_dir>
# ==============================================================================

if [ "$#" -ne 2 ]; then
    echo "Error: Incorrect number of arguments."
    echo "Usage: $0 <image_input_path> <output_path>"
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

INPUT_PATH=$(realpath "$1")
OUTPUT_PATH=$(realpath "$2")
WEIGHT_PATH="${WEIGHT_PATH:-$REPO_ROOT/Tversky.safetensors}"

INPUT_BASE="${INPUT_PATH%/}"
TEXT_RESULT_DIR="${INPUT_BASE}_text_result"
NO_TEXT_DIR="${INPUT_BASE}_no_text"
LAYER_INTERMEDIATE_DIR="${INPUT_BASE}_layer_intermediate"

echo "=========================================="
echo "SeLD Pipeline Started"
echo "Input Directory:              $INPUT_PATH"
echo "Final Output:                 $OUTPUT_PATH"
echo "BiRefNet Weights:             $WEIGHT_PATH"
echo "------------------------------------------"
echo "1. Text Detection Output:     $TEXT_RESULT_DIR"
echo "2. Inpainting Output:         $NO_TEXT_DIR"
echo "3. Layer Decomposition:       $LAYER_INTERMEDIATE_DIR"
echo "=========================================="

set -e

echo -e "\n[Step 1/4] Running Text Detection and Cropping..."
cd "$REPO_ROOT/text_detection"
uv run python text_process.py \
  --input_dir "$INPUT_PATH" \
  --output_dir "$TEXT_RESULT_DIR"

echo -e "\n[Step 2/4] Running Background Inpainting (LaMa)..."
cd "$REPO_ROOT/inpainting"
uv run python batch_inpaint_lama_dualmask.py \
  --images_dir "$INPUT_PATH" \
  --result_dir "$TEXT_RESULT_DIR" \
  --out_dir "$NO_TEXT_DIR" \
  --device cuda

echo -e "\n[Step 3/4] Running Semantic Layer Decomposition (BiRefNet)..."
cd "$REPO_ROOT/layer_decomposition"
uv run python src/layerd/matting/birefnet/infer_semantic.py \
  --input "$NO_TEXT_DIR" \
  --output "$LAYER_INTERMEDIATE_DIR" \
  --weight "$WEIGHT_PATH"

echo -e "\n[Step 4/4] Assembling and Merging Final Layers..."
cd "$REPO_ROOT"
uv run --with pillow python scripts/organize_layers.py \
  --text_dir "$TEXT_RESULT_DIR" \
  --other_dir "$LAYER_INTERMEDIATE_DIR" \
  --output_dir "$OUTPUT_PATH"

rm -rf "$REPO_ROOT/inpainting/_lama_work"

echo -e "\n=========================================="
echo "Pipeline Completed Successfully!"
echo "Results saved to: $OUTPUT_PATH"
echo "=========================================="
