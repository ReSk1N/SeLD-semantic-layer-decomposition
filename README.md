# SeLD: Semantic Layer Decomposition

![SeLD Poster](assets/poster.png)

## Overview

**SeLD (Semantic Layer Decomposition)** is a modular 4-stage pipeline for decomposing complex raster graphic designs and digital collages into clean, editable semantic RGBA layers (**Background**, **Photos/Images**, **SVG/Vector Graphics**, and **Text**).

Instead of treating layer decomposition as generic binary foreground extraction, SeLD reformulates it as **3-Class Semantic Segmentation** powered by a fine-tuned **BiRefNet**, a **Hybrid Loss** (Weighted Cross-Entropy + Tversky + Multi-Class IoU), a **Domain-Aware Inference Engine** (Hierarchical Priority + Hysteresis Connectivity + Gap Bridging), and **LaMa** inpainting—improving the benchmark score from **0.329** (baseline) to **0.508–0.530**.

## Key Innovations

1. **3-Class Semantic Reformulation**
   - **Class 0 — Background:** Canvas or underlying layer.
   - **Class 1 — SVG / Graphics:** Sharp, flat elements (frames, stickers, icons).
   - **Class 2 — Image / Photo:** Natural photographic elements (people, objects).
2. **Hybrid Loss for Extreme Class Imbalance**
   - **Weighted Cross-Entropy (`1:10:10`)** to elevate rare graphic/photo foreground classes.
   - **Tversky Loss** to penalize false positives harder than false negatives and suppress background artifacts.
   - **Multi-Class IoU Loss** for crisp alpha/boundary delineation.
3. **Domain-Aware Inference Engine**
   - **Hierarchical Priority:** Prioritizes high-confidence SVG graphics before photographic layers, matching real graphic design stacking order.
   - **Hysteresis Region Growing:** Dual-thresholding (high threshold for confident seeds, low threshold for connected expansion) preserves fine details such as hair without introducing disconnected noise.
   - **Gap Bridging:** Morphological post-processing heals small mask disconnections before LaMa inpainting.

## Pipeline Architecture

```text
Input Collage
   │
   ▼
[1] text_detection/       PaddleOCR text detection, cropping & bbox metadata
   │
   ▼
[2] inpainting/           Dual-mask LaMa background restoration (text removal)
   │
   ▼
[3] layer_decomposition/  Iterative 3-class BiRefNet segmentation + LaMa loop
   │
   ▼
[4] scripts/organize_layers.py   Bottom-to-top RGBA layer assembly (BG -> FG -> Text)
```

## Evaluation & Ablation Results

Evaluated on the DLCV Final Challenge layer decomposition benchmark:

| Pipeline Variant | Total Score | Global Reconstruction | Per-Layer Reconstruction |
| :--- | :---: | :---: | :---: |
| **Full Pipeline + Hybrid Loss (Ours)** | **0.508** | **0.852** | **0.587** |
| Full Pipeline (CE + IoU Only) | 0.505 | 0.859 | 0.601 |
| Full Pipeline (No Finetuning) | 0.403 | 0.789 | 0.719 |
| Original Baseline | 0.329 | 0.861 | 0.766 |

*(With domain-aware inference refinements, the full SeLD framework reaches **0.530** overall score.)*

## Quickstart

### 1. Clone & Install `uv`
```bash
git clone https://github.com/ReSk1N/SeLD-semantic-layer-decomposition.git
cd SeLD-semantic-layer-decomposition
pip install uv
```
Each pipeline stage (`text_detection/`, `inpainting/`, `layer_decomposition/`) manages its own isolated `uv` environment via `pyproject.toml` and `uv.lock`.

### 2. Download Fine-Tuned BiRefNet Checkpoint
```bash
bash scripts/download_checkpoint.sh
```
Place `Tversky.safetensors` in the repository root (or set `WEIGHT_PATH=/path/to/weights.safetensors`).

### 3. Run End-to-End Inference
```bash
bash scripts/run_pipeline.sh ./examples/inputs ./outputs
```
Sample inputs and decomposed RGBA layer outputs are included under `examples/`.

### 4. Fine-Tune 3-Class BiRefNet
Edit `layer_decomposition/configs/semantic_train.yaml` (set `data_root` to your dataset directory), then run:
```bash
cd layer_decomposition
uv run python tools/train.py config_path=configs/semantic_train.yaml data_root=/path/to/dataset
```

### 5. Run Evaluation Suite
```bash
cd evaluation
python eval.py --sample_index 0
python -m unittest discover -s tests
```

## Repository Structure

```text
├── assets/
│   └── poster.png                      # Project overview poster
├── text_detection/                     # Stage 1: PaddleOCR text layer extraction
│   ├── text_process.py
│   ├── pyproject.toml & uv.lock
│   └── requirements.txt
├── inpainting/                         # Stage 2: Dual-mask LaMa background inpainting
│   ├── batch_inpaint_lama_dualmask.py
│   ├── pyproject.toml & uv.lock
│   └── requirements.txt
├── layer_decomposition/                # Stage 3: Fine-tuned 3-class BiRefNet + LayerD
│   ├── src/layerd/                     # Core package (matting, models, data, evaluation)
│   ├── configs/semantic_train.yaml     # Training configuration
│   ├── tools/                          # Training, inference & Crello matting scripts
│   ├── scripts/                        # Dataset preprocessing & layer assembly helpers
│   ├── tests/                          # Unit tests
│   └── pyproject.toml
├── scripts/
│   ├── run_pipeline.sh                 # End-to-end 4-stage inference runner
│   ├── organize_layers.py              # Bottom-to-top RGBA layer merger
│   └── download_checkpoint.sh          # Checkpoint downloader
├── evaluation/                         # Crello & multi-layer evaluation suite
│   ├── eval.py
│   ├── src/
│   └── tests/
├── examples/                           # Sample input collages & decomposed RGBA outputs
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Acknowledgments

Built upon [LayerD](https://github.com/CyberAgentAILab/layerd), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), [LaMa](https://github.com/advimman/lama), and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR). Developed for the NTU Deep Learning for Computer Vision (DLCV) final project.
