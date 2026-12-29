# SeLD: Semantic Layer Decomposition

![SeLD Poster](assets/poster.png)

4-stage pipeline for decomposing raster graphic designs and digital collages into separate RGBA layers (Background, Photos/Images, SVG/Vector Graphics, and Text).

Rather than binary foreground extraction, SeLD splits non-text layers with a 3-class fine-tuned BiRefNet (Background / SVG / Image), trained with Weighted Cross-Entropy + Tversky + Multi-Class IoU loss, paired with hysteresis region growing, ghost-artifact cleanup, and LaMa inpainting. On the DLCV final challenge benchmark, this improves the score from 0.329 (baseline) to 0.508-0.530.

## Method Summary
- **3-Class Segmentation**: Class 0 = Background, Class 1 = SVG/flat graphics (frames, icons, stickers), Class 2 = Photographic elements.
- **Hybrid Loss**: Weighted Cross-Entropy (`1:10:10`) for class imbalance, Tversky loss (`alpha=0.7, beta=0.3`) to penalize false positives harder than false negatives, and Multi-Class IoU loss for cleaner boundaries.
- **Inference Post-Processing**: Small-object boosting for foreground stickers, dual-threshold hysteresis growing (with flat-color expansion for SVGs), primary component grouping, and ghost detection with OpenCV Telea fallback when LaMa leaves faint outlines.

## Pipeline
```text
Input Collage
   |
   v
[1] text_detection/              PaddleOCR detection, stroke masking & bbox_info.json
   |
   v
[2] inpainting/                  Dual-mask LaMa text removal
   |
   v
[3] layer_decomposition/         Iterative 3-class BiRefNet + LaMa peeling loop
   |
   v
[4] scripts/organize_layers.py   Bottom-to-top RGBA assembly (BG -> FG -> Text)
```

## Ablation Results (DLCV Benchmark)
| Pipeline Variant | Total Score | Global Reconstruction | Per-Layer Reconstruction |
| :--- | :---: | :---: | :---: |
| Full Pipeline + Hybrid Loss | 0.508 | 0.852 | 0.587 |
| Full Pipeline (CE + IoU Only) | 0.505 | 0.859 | 0.601 |
| Full Pipeline (No Finetuning) | 0.403 | 0.789 | 0.719 |
| Original Baseline | 0.329 | 0.861 | 0.766 |

With the full inference refinements in `semantic_layerd.py`, the overall score reaches 0.530.

## Setup & Usage
Each stage (`text_detection/`, `inpainting/`, `layer_decomposition/`) uses an isolated `uv` environment (`pyproject.toml` + `uv.lock`).

```bash
git clone https://github.com/ReSk1N/SeLD-semantic-layer-decomposition.git
cd SeLD-semantic-layer-decomposition
pip install uv

# Download fine-tuned BiRefNet checkpoint (places Tversky.safetensors in repo root)
bash scripts/download_checkpoint.sh

# Run end-to-end inference
bash scripts/run_pipeline.sh ./examples/inputs ./outputs
```

Training 3-class BiRefNet (set `data_root` in `layer_decomposition/configs/semantic_train.yaml`):
```bash
cd layer_decomposition
uv run python tools/train.py config_path=configs/semantic_train.yaml data_root=/path/to/dataset
```

Evaluation:
```bash
cd evaluation
python eval.py --sample_index 0
python -m unittest discover -s tests
```

## Acknowledgments
Built on [LayerD](https://github.com/CyberAgentAILab/layerd), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), [LaMa](https://github.com/advimman/lama), and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) for the NTU DLCV final project.
