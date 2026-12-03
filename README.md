# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end, fully local and free pipeline on **circuit-board images**:

1. **Collect and auto-label** – Playwright scrapes images, Grounding DINO labels them zero-shot, the result is saved and validated as COCO JSON.
2. **Train** – a custom residual CNN detector (written from scratch, no pre-built backbone) with a hand-written loss, training loop, LR scheduler, early stopping and TensorBoard tracking.
3. **Audit** – a local RAG assistant (Chroma + MiniLM embeddings + Ollama `qwen2.5:3b`) that answers questions about the dataset and the training run, grounded in retrieved chunks and in custom Python tools that compute areas, class balance and training health.

```
Wikimedia Commons ──Playwright──▶ data/raw_images
                                       │ Grounding DINO (zero-shot)
                                       ▼
                       data/annotations/instances.json  (COCO, validated)
                                       │ dataset.py (OpenCV letterbox + affine)
                                       ▼
                  train.py ──▶ checkpoints/best.pt, logs/*.json*, runs/ (TensorBoard)
                                       │
                                       ▼
        llm_auditor.py: chunk → embed → Chroma → retrieve → LLM ⇄ tools
```

## Results at a glance

| Item | Value |
|---|---|
| Dataset | 219 images, 372 boxes, 3 classes (circuit_board 242, microchip 37, capacitor 93) |
| Split | 175 train / 44 validation (seed 42) |
| Model | custom residual CNN, 6.71 M parameters, 320 x 320 input |
| Best validation mAP@0.5 | **0.3445** (epoch 91 of 100) |
| AP@0.5 per class | circuit_board **0.9131**, capacitor 0.0822, microchip 0.0383 |
| Training time | about 3.7 s/epoch on a laptop RTX 4050 (6 GB), roughly 6 minutes for 100 epochs |

The overall score is modest because the labels are automatic, the dataset is small, and two of the three classes are tiny objects (see [Honest analysis](#honest-analysis)). Every stage of the pipeline is implemented, tested and logged.

| Training curves | Augmented samples and validation predictions |
|---|---|
| ![curves](docs/tensorboard_curves.png) | ![images](docs/tensorboard_augmented.png) |

## Repository layout

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper + Grounding DINO annotation + COCO validation + overlay images |
| `dataset.py` | PyTorch `Dataset`/`DataLoader` that parses COCO JSON, OpenCV preprocessing, geometry self-tests |
| `train.py` | Custom CNN, loss, manual training loop, LR scheduler, early stopping, mAP, TensorBoard |
| `llm_auditor.py` | RAG pipeline with tool calling, demo mode and transcript logging |
| `requirements.txt` | Exact pinned versions of every dependency |
| `logs/` | `training_metrics.jsonl`, `final_metrics.json`, `val_predictions.jpg`, `auditor_demo.md` |
| `checkpoints/best.pt` | Best weights (by validation mAP@0.5) |
| `data/annotations/` | `instances.json` (COCO) and `detection_scores.json` (labeler confidences) |
| `data/sources.json` | Source page and search query of every scraped image |
| `data/overlays/`, `data/augment_check.jpg` | Visual checks of the labels and the augmentations |
| `docs/` | TensorBoard screenshots |

Raw images are not committed (they are third-party files with per-file licences). `collect_and_annotate.py` re-creates them, and `data/sources.json` records where each one came from.

## Setup (Windows, tested on Python 3.11.9, NVIDIA GPU)

```bat
git clone https://github.com/ZeR0-DaWn/ai-intern-pipeline.git
cd ai-intern-pipeline
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

`requirements.txt` starts with the PyTorch CUDA 12.4 index so the GPU build of torch is installed. On a machine without an NVIDIA GPU everything still runs on CPU (slower).

For Phase 3 install [Ollama](https://ollama.com/download), keep the app running, and pull the model once:

```bat
ollama pull qwen2.5:3b
```

Before the first scrape, replace `CHANGE_ME@example.com` in `USER_AGENT` (top of `collect_and_annotate.py`) with a real contact address; Wikimedia asks scrapers to identify themselves.

## Running the pipeline

```bat
python collect_and_annotate.py          :: Phase 1: scrape, label, validate (add --skip-scrape to relabel only)
python dataset.py                       :: geometry self-tests + data/augment_check.jpg
python train.py --epochs 2              :: optional smoke test
python train.py                         :: full training (100 epochs)
tensorboard --logdir runs               :: curves and images, in a second terminal
python llm_auditor.py --demo            :: Phase 3 logged demo (Ollama must be running)
python llm_auditor.py                   :: interactive auditor chat
```

## Phase 1 – Collection and zero-shot annotation

**Scraping.** Playwright (Chromium) opens Wikimedia Commons search result pages for six circuit-board queries, collects the file links, and downloads each image through the browser context (width 1280 px). Images with a short side below 600 px and duplicate pixel content are rejected. The run targets 220 images; 219 ended up in the labeled dataset.

**Auto-labeling.** `IDEA-Research/grounding-dino-tiny` (Hugging Face, runs locally) is prompted with `circuit board. microchip. capacitor.` (box threshold 0.30, text threshold 0.25). The returned phrases are mapped to categories, then cleaned:

- boxes are clipped to the image and tiny boxes (< 0.03 % of the image) are dropped;
- microchip and capacitor boxes larger than **35 %** of the image are dropped, because Grounding DINO sometimes assigns small-part labels to whole boards (seen in the first overlay review; circuit boards are exempt);
- class-wise NMS (IoU 0.5) removes duplicates;
- images without any detection are removed.

**COCO output and validation.** `data/annotations/instances.json` contains `info`, `licenses`, `images`, `annotations` (bbox `[x, y, w, h]`, `area`, `iscrowd`, box-polygon `segmentation`) and `categories`. `validate_coco()` checks unique ids, existing files and matching image sizes, positive in-bounds boxes, `area == w*h`, valid category ids, and finally loads the file with the reference `pycocotools` API. The pipeline stops if validation fails. Eight overlay images are written to `data/overlays/` for a visual check.

## Preprocessing and geometry (`dataset.py`)

`CocoDetectionDataset` parses the COCO JSON directly and yields `(image, target)` with `boxes` (xyxy pixels), `labels`, `masks`, `image_id`, `orig_size` and the `matrix` that maps the original image to the network canvas.

- **Resize:** aspect-preserving letterbox to 320 x 320 (grey padding); large images are first reduced with `INTER_AREA` to avoid aliasing.
- **Normalization:** ImageNet mean/std on RGB floats.
- **Affine augmentation (training only):** rotation ±15°, scale 0.8–1.2, shear ±5°, translation ±10 %, horizontal flip 50 %, vertical flip 20 %, plus mild brightness/contrast jitter. Augmentation is deterministic per `(seed, epoch, index)`.
- **Boxes and masks stay correct:** letterbox and affine are composed into **one 3x3 matrix** in continuous pixel coordinates (with the half-pixel correction between OpenCV index coordinates and COCO edges). The same matrix warps the image and transforms the annotation *polygons*; polygons are then clipped to the frame (Sutherland–Hodgman), the box is the extent of the visible polygon, and masks are rasterised from the same polygons. Objects less than 35 % visible are dropped.

`python dataset.py` runs two self-tests:

1. **Synthetic test** – a white rectangle on a black image goes through 300 random transforms; the box derived from the matrix must match the box of the warped white pixels (observed worst-case IoU 0.98 for boxes, 0.96 for masks).
2. **Real-data test** – on real samples every box lies inside the canvas and matches its mask extent to within 1.5 px.

## Phase 2 – Custom detector (`train.py`)

### Architecture (`DetectionNet`, 6.71 M parameters)

| Stage | Output stride | Channels | Blocks |
|---|---|---|---|
| Stem: 5x5 conv (s2) + 3x3 conv | 2 | 32 | – |
| Stage 1 | 4 | 64 | 1 residual |
| Stage 2 | 8 | 128 | 2 residual |
| Stage 3 (C4) | 16 | 192 | 2 residual |
| Stage 4 (C5) | 32 | 256 | 2 residual |
| Neck: 1x1 reduce + 2x upsample + concat with C4 + 3x3 conv + residual | 16 | 192 | 1 residual |
| Head: 3x3 conv + 1x1 conv | 16 | 5 + 3 | – |

The output is a 20 x 20 grid; every cell predicts objectness, a box (centre offset and log-size) and class logits.

**Design decisions**

- **Depth (26 convolution layers).** Boards are large, but chips and capacitors need fine detail and context (where a component sits on a board). Four stride-2 stages give a receptive field that covers a whole board, while 1–2 blocks per stage keep the network trainable from scratch on 175 images.
- **Kernel sizes.** One 5x5 stem convolution gives a larger receptive field on the raw 320 px image at the cost of a single layer; everything else uses 3x3 kernels (two stacked 3x3 layers see a 5x5 area with fewer parameters and an extra non-linearity). 1x1 convolutions only change channel counts (neck reduce, prediction head).
- **Skip connections.** Residual blocks (identity skip around two 3x3 convs) keep gradients flowing through a network trained from scratch and let blocks learn small corrections. A lateral skip joins the stride-32 context with the stride-16 features, so the head sees both "what is this" (deep) and "where exactly" (shallow), which matters for the small components.
- **BatchNorm + SiLU**, Kaiming initialisation, and an objectness bias prior of 0.01 so the focal loss starts stable.
- **Stride-16 head.** A 20 x 20 grid is a deliberate trade-off between small-object resolution and speed on a 6 GB laptop GPU.

### Loss, optimisation and training loop (all written by hand)

- **Loss** = 1.0 x focal objectness (α 0.25, γ 2) + 5.0 x GIoU box loss + 1.0 x multi-label BCE for classes, normalised by the number of positive cells. Targets use the YOLOv5-style assignment (centre cell plus the nearest horizontal and vertical neighbour).
- **Loop:** `model.train()`, `zero_grad(set_to_none=True)`, forward, loss in float32, `backward`, gradient-norm clipping (10.0), `optimizer.step()`; validation under `model.eval()` and `torch.no_grad()`. Tensors are moved to the device explicitly; optional mixed precision (`--amp`) uses `GradScaler` with `unscale_` before clipping. Non-finite losses skip the step.
- **Optimiser and scheduler:** AdamW (lr 2e-3, weight decay 1e-4); 3-epoch linear warm-up followed by cosine annealing to 1 % of the base rate (`SequentialLR`).
- **Early stopping:** monitors validation mAP@0.5 (patience 20, minimum 30 epochs). In the reported run it did not trigger; the best epoch was 91 of 100, and the best checkpoint is restored for the final evaluation.
- **Metric:** mAP@0.5 implemented from scratch (score-sorted matching, all-point interpolated AP per class).
- **Tracking (TensorBoard):** all losses, `val_map50`, learning rate and gradient norm every epoch, a grid of **freshly augmented training images with their boxes every epoch**, validation predictions every 5 epochs, and the run configuration. A machine-readable copy of the metrics is written to `logs/training_metrics.jsonl` (also ingested by Phase 3).
- **Reproducibility:** all RNGs seeded (42), deterministic cuDNN, seeded split and augmentation stream, pinned `requirements.txt`.

### Final training log (best checkpoint)

```
Epoch 100/100 | train 2.4659 | val 2.8896 | mAP50 0.3320 | lr 2.05e-05 | 3.7s
Final (best epoch 91): mAP50 0.3445 | per-class AP50 {'circuit_board': 0.9131, 'microchip': 0.0383, 'capacitor': 0.0822}
```

Lowest validation loss was 2.7838 at epoch 75; the final train/validation gap is 0.42, with no strong overfitting signal.

### Honest analysis

- **Circuit boards are detected well (AP 0.91)**: large objects, present in every image, plentiful labels.
- **Microchip (0.04) and capacitor (0.08) are weak.** Likely causes: only 37 microchip and 93 capacitor labels (class imbalance 6.5 : 1), noisy zero-shot labels for small parts, and a stride-16 grid that is coarse for tiny objects. Microchip is the weakest class and also the rarest; capacitor boxes are even smaller than microchip boxes but score better, so label scarcity looks like the stronger explanation than box size.
- **The validation set is small** (44 images, few boxes of the minority classes), so mAP is noisy from epoch to epoch.
- The labels were never hand-corrected. Human review of the minority classes would be the first improvement, followed by a stride-8 head and class-balanced sampling.

## Phase 3 – Agentic RAG data auditor (`llm_auditor.py`)

**Ingestion and chunking.** The COCO file and the training log are converted into 81 semantic chunks rather than raw JSON slices: a dataset overview, one statistics chunk per class, annotation chunks (4 images per chunk, with boxes and area ratios), a training overview, training-metric chunks (5 epochs each) and the final-metrics chunk.

**Embedding and retrieval.** `all-MiniLM-L6-v2` embeddings (CPU) are stored in a persistent Chroma collection (`vector_store/`, cosine space). For each question the top-4 chunks are retrieved and supplied to the LLM as context with their ids.

**LLM and tools.** A local `qwen2.5:3b` (via Ollama, temperature 0) answers with the retrieved chunks and may call five custom Python tools that parse the annotation JSON and the metrics log:

| Tool | What it computes |
|---|---|
| `find_small_boxes(max_area_ratio, category, limit)` | boxes whose area is a tiny fraction of the image, with counts per class and examples |
| `class_balance()` | annotations, share and images per class, imbalance ratio and verdict |
| `box_area_stats(category)` | min/median/mean/max box area in pixels and as image fraction |
| `training_summary()` | best/final epoch, loss gap, overfitting assessment |
| `class_report()` | per-class AP50 beside counts and box sizes, with a ready-made summary sentence |

Tool arguments are validated and unknown ones dropped; tool results are returned to the model for the final answer. The demo mode forces a tool call for the two analysis questions if the model skips it.

### Demo run (`python llm_auditor.py --demo`, full transcript in `logs/auditor_demo.md`)

**Q1 – "Are there suspiciously small bounding boxes in the dataset? Which classes do they belong to?"**

Tool call: `find_small_boxes {"max_area_ratio": 0.002}` → `{"threshold_percent_of_image": 0.2, "annotations_checked": 372, "small_count": 0, "small_percent": 0.0, ...}`

> No suspiciously small bounding boxes were found in the dataset. The threshold for a bounding box to be considered small is set at 0.2% of the image area. No boxes in the dataset fall below this threshold.

**Q2 – "Is the dataset balanced across the classes? How large is the imbalance?"**

Tool call: `class_balance {}` → `{"total_annotations": 372, "per_class": {"circuit_board": 242, "microchip": 37, "capacitor": 93}, "imbalance_ratio_max_to_min": 6.54, "verdict": "severely imbalanced"}`

> The dataset is severely imbalanced across the classes. The imbalance ratio between the largest and smallest class is 6.54. The class 'circuit_board' has the highest percentage of annotations (65.05%), while 'microchip' has the lowest (9.95%). The class 'capacitor' has a moderate percentage (25.0%). This imbalance could lead to poor generalization of the model.

**Q3 – "How did the training go, and is there any sign of overfitting?"**

Tool call: `training_summary {}` → best mAP@0.5 0.3445 at epoch 91, lowest validation loss 2.7838 at epoch 75, no overfitting signal.

> The training went as expected with no strong signs of overfitting. The best validation mAP@0.5 was 0.3445 at epoch 91, and the lowest validation loss was 2.7838 at epoch 75. The final train loss was 2.4659 and the final validation loss was 2.8896, with a loss gap of 0.4237. There was no indication of the validation loss rising after the minimum, suggesting no overfitting.

**Q4 – "Using the final per-class AP50 results, which class has the weakest detection quality, and could the class counts and box sizes explain that?"**

Tool call: `class_report {}` → weakest class by AP50 is microchip (0.0383), it also has the fewest annotations (37 of 372).

> The class with the weakest detection quality based on AP50 is the microchip class with an AP50 of 0.0383. This class has the fewest annotations (37 out of 372, 9.95%). The class counts and box sizes could explain this poor detection quality. The microchip class has a smaller median area ratio (0.10017) compared to the circuit_board class (0.75483), which could indicate that microchips are often smaller and harder to detect. Additionally, the microchip class has the fewest annotations, suggesting that it might be underrepresented in the training data, leading to poor detection performance.

The numbers in every answer come from the tool results printed above it; the 3B model can still word things loosely, which is why the tool output is logged next to each answer.

## Data and licensing note

Images come from Wikimedia Commons search results; each file keeps its own licence (see `data/sources.json` for the page of every image). They are used here for an educational exercise and are not redistributed in this repository.

## Mapping to the assignment

| Deliverable | Where |
|---|---|
| Playwright scraper + zero-shot annotation | `collect_and_annotate.py` |
| Custom PyTorch Dataset with OpenCV preprocessing | `dataset.py` |
| Training loop, custom CNN, scheduler, TensorBoard | `train.py` |
| RAG pipeline with tool calling and demo queries | `llm_auditor.py`, `logs/auditor_demo.md` |
| Pinned dependencies | `requirements.txt` |
| Documentation and logged end-to-end demo | this README |
