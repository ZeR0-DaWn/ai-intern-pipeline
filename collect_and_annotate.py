"""Phase 1: scrape circuit-board images and auto-label them in COCO JSON.

Pipeline
    1. Playwright scrapes images from Wikimedia Commons search results.
    2. Grounding DINO (zero-shot) detects objects in every image.
    3. Detections are written as COCO JSON and validated before Phase 2.

Usage
    python collect_and_annotate.py
    python collect_and_annotate.py --skip-scrape   # re-run labeling only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, quote_plus, unquote

import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from pycocotools.coco import COCO
from torchvision.ops import batched_nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

LOGGER = logging.getLogger("collect_and_annotate")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw_images"
OVERLAY_DIR = DATA_DIR / "overlays"
ANN_PATH = DATA_DIR / "annotations" / "instances.json"
SOURCES_PATH = DATA_DIR / "sources.json"
SCORES_PATH = DATA_DIR / "annotations" / "detection_scores.json"

COMMONS = "https://commons.wikimedia.org"
# Wikimedia asks scrapers to identify themselves. Put your own email here.
USER_AGENT = (
    "AIInternAssignmentBot/1.0 "
    "(educational project; contact: testtmail004@gmail.com)"
)
SEARCH_QUERIES = (
    "printed circuit board",
    "circuit board electronics",
    "motherboard",
    "PCB close up",
    "electronic circuit board components",
    "integrated circuit board",
)
ALLOWED_EXT = (".jpg", ".jpeg", ".png")
IMAGE_WIDTH = 1280          # requested width of the downloaded image
MIN_SIDE = 600              # reject images whose shorter side is smaller
PAGE_LIMIT = 50             # search results per page
MAX_PAGES_PER_QUERY = 6
REQUEST_DELAY = 0.4         # seconds between downloads (be polite)

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.25
NMS_IOU = 0.5
MIN_AREA_RATIO = 0.0003     # drop boxes smaller than 0.03 % of the image
MAX_AREA_RATIO = 0.35       # drop near-full-image boxes (except boards)
NUM_OVERLAYS = 8

# Each category: the text prompt for Grounding DINO plus keywords used to
# map the model's returned phrase back to a category id.
CATEGORIES = (
    {"id": 1, "name": "circuit_board", "supercategory": "electronics",
     "prompt": "circuit board", "keywords": ("circuit", "board", "pcb")},
    {"id": 2, "name": "microchip", "supercategory": "electronics",
     "prompt": "microchip", "keywords": ("chip", "integrated")},
    {"id": 3, "name": "capacitor", "supercategory": "electronics",
     "prompt": "capacitor", "keywords": ("capacitor",)},
)
BOARD_CATEGORY_ID = 1


def setup_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# --------------------------------------------------------------------------
# Step 1: Playwright scraping
# --------------------------------------------------------------------------
def extract_file_titles(page, query: str, offset: int) -> list[str]:
    """Open one Commons search page and return image file names found."""
    url = (
        f"{COMMONS}/w/index.php?search={quote_plus(query)}"
        f"&title=Special:Search&profile=advanced&fulltext=1&ns6=1"
        f"&limit={PAGE_LIMIT}&offset={offset}"
    )
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    hrefs = page.eval_on_selector_all(
        'a[href^="/wiki/File:"]',
        "els => els.map(e => e.getAttribute('href'))",
    )
    titles: list[str] = []
    for href in hrefs:
        name = unquote(href[len("/wiki/File:"):]).split("#")[0]
        if name.lower().endswith(ALLOWED_EXT) and name not in titles:
            titles.append(name)
    return titles


def download_image(context, name: str) -> np.ndarray | None:
    """Download one file through Playwright and decode it to BGR."""
    url = (
        f"{COMMONS}/wiki/Special:FilePath/"
        f"{quote(name.replace(' ', '_'))}?width={IMAGE_WIDTH}"
    )
    response = None
    for attempt in range(2):
        try:
            response = context.request.get(url, timeout=60000)
        except Exception as exc:  # network errors are expected sometimes
            LOGGER.warning("Download failed for %s: %s", name, exc)
            return None
        if response.status != 429:
            break
        time.sleep(5 * (attempt + 1))
    if response is None or not response.ok:
        return None
    buffer = np.frombuffer(response.body(), dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def scrape_images(target: int, headless: bool) -> list[dict]:
    """Scrape at least `target` unique, large images into RAW_DIR."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        try:
            for query in SEARCH_QUERIES:
                for page_idx in range(MAX_PAGES_PER_QUERY):
                    if len(manifest) >= target:
                        break
                    titles = extract_file_titles(
                        page, query, page_idx * PAGE_LIMIT)
                    if not titles:
                        break
                    for name in titles:
                        if len(manifest) >= target:
                            break
                        if name in seen_names:
                            continue
                        seen_names.add(name)
                        image = download_image(context, name)
                        time.sleep(REQUEST_DELAY)
                        if image is None or min(image.shape[:2]) < MIN_SIDE:
                            continue
                        digest = hashlib.md5(image.tobytes()).hexdigest()
                        if digest in seen_hashes:
                            continue
                        seen_hashes.add(digest)
                        file_name = f"img_{len(manifest) + 1:04d}.jpg"
                        cv2.imwrite(
                            str(RAW_DIR / file_name), image,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                        manifest.append({
                            "file_name": file_name,
                            "source_title": name,
                            "source_url": (
                                f"{COMMONS}/wiki/File:"
                                f"{quote(name.replace(' ', '_'))}"),
                            "query": query,
                        })
                        if len(manifest) % 10 == 0:
                            LOGGER.info("Scraped %d/%d images",
                                        len(manifest), target)
                if len(manifest) >= target:
                    break
        finally:
            browser.close()

    SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SOURCES_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Scraping done: %d images saved to %s",
                len(manifest), RAW_DIR)
    return manifest


# --------------------------------------------------------------------------
# Step 2: Grounding DINO zero-shot annotation
# --------------------------------------------------------------------------
def match_category(label: str) -> dict | None:
    """Map a phrase returned by Grounding DINO to one of our categories."""
    text = label.lower()
    for category in CATEGORIES:
        if any(keyword in text for keyword in category["keywords"]):
            return category
    return None


class GroundingDinoAnnotator:
    """Thin wrapper around Grounding DINO for zero-shot detection."""

    def __init__(self, model_id: str, device: str) -> None:
        self.device = device
        self.prompt = ". ".join(c["prompt"] for c in CATEGORIES) + "."
        LOGGER.info("Loading %s on %s (first run downloads ~700 MB)",
                    model_id, device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id).to(device).eval()

    def _post_process(self, outputs, input_ids, size: tuple[int, int]):
        """Call the processor, tolerating transformers API differences."""
        kwargs = {"text_threshold": TEXT_THRESHOLD, "target_sizes": [size]}
        try:
            results = self.processor.post_process_grounded_object_detection(
                outputs, input_ids, threshold=BOX_THRESHOLD, **kwargs)
        except TypeError:
            results = self.processor.post_process_grounded_object_detection(
                outputs, input_ids, box_threshold=BOX_THRESHOLD, **kwargs)
        return results[0]

    @torch.inference_mode()
    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        """Return filtered detections as dicts with xyxy boxes in pixels."""
        height, width = image_bgr.shape[:2]
        pil_image = Image.fromarray(cv2.cvtColor(image_bgr,
                                                 cv2.COLOR_BGR2RGB))
        inputs = self.processor(
            images=pil_image, text=self.prompt, return_tensors="pt"
        ).to(self.device)
        outputs = self.model(**inputs)
        result = self._post_process(outputs, inputs.input_ids,
                                    (height, width))

        labels = result.get("text_labels") or result["labels"]
        boxes = result["boxes"].float().cpu()
        scores = result["scores"].float().cpu()

        kept_boxes, kept_scores, kept_cats = [], [], []
        image_area = float(height * width)
        for box, score, label in zip(boxes, scores, labels):
            category = match_category(str(label))
            if category is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            x1, x2 = max(0.0, x1), min(float(width), x2)
            y1, y2 = max(0.0, y1), min(float(height), y2)
            area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / image_area
            if x2 - x1 < 2 or y2 - y1 < 2 or area_ratio < MIN_AREA_RATIO:
                continue
            if (area_ratio > MAX_AREA_RATIO
                    and category["id"] != BOARD_CATEGORY_ID):
                continue
            kept_boxes.append([x1, y1, x2, y2])
            kept_scores.append(float(score))
            kept_cats.append(category["id"])

        if not kept_boxes:
            return []
        keep = batched_nms(
            torch.tensor(kept_boxes), torch.tensor(kept_scores),
            torch.tensor(kept_cats), NMS_IOU).tolist()
        return [
            {"category_id": kept_cats[i], "bbox_xyxy": kept_boxes[i],
             "score": kept_scores[i]}
            for i in keep
        ]


def build_coco(annotator: GroundingDinoAnnotator,
               image_paths: list[Path]) -> tuple[dict, dict]:
    """Run detection on all images and assemble the COCO dictionary."""
    coco = {
        "info": {
            "description": "Auto-labeled circuit-board dataset "
                           "(Grounding DINO zero-shot)",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [{
            "id": 1,
            "name": "Wikimedia Commons (licence differs per file)",
            "url": f"{COMMONS}/wiki/Commons:Licensing",
        }],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": c["id"], "name": c["name"],
             "supercategory": c["supercategory"]}
            for c in CATEGORIES
        ],
    }
    scores: dict[int, float] = {}
    image_id, ann_id = 0, 0

    for index, path in enumerate(image_paths, start=1):
        image = cv2.imread(str(path))
        if image is None:
            LOGGER.warning("Unreadable image skipped: %s", path.name)
            continue
        detections = annotator.detect(image)
        if not detections:
            LOGGER.info("[%d/%d] %s: no detections, image dropped",
                        index, len(image_paths), path.name)
            continue

        image_id += 1
        height, width = image.shape[:2]
        coco["images"].append({
            "id": image_id, "file_name": path.name, "width": width,
            "height": height, "license": 1,
        })
        for det in detections:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            box_w, box_h = x2 - x1, y2 - y1
            ann_id += 1
            coco["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": det["category_id"],
                "bbox": [round(x1, 2), round(y1, 2),
                         round(box_w, 2), round(box_h, 2)],
                "area": round(box_w * box_h, 2),
                "iscrowd": 0,
                # Box polygon so mask utilities (annToMask) work as well.
                "segmentation": [[round(x1, 2), round(y1, 2),
                                  round(x2, 2), round(y1, 2),
                                  round(x2, 2), round(y2, 2),
                                  round(x1, 2), round(y2, 2)]],
            })
            scores[ann_id] = round(det["score"], 4)
        LOGGER.info("[%d/%d] %s: %d detections", index, len(image_paths),
                    path.name, len(detections))
    return coco, scores


# --------------------------------------------------------------------------
# Step 3: COCO validation
# --------------------------------------------------------------------------
def validate_coco(path: Path, image_dir: Path) -> None:
    """Check COCO schema compliance; raise ValueError when invalid."""
    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []

    for key in ("images", "annotations", "categories"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Missing or invalid top-level key: {key}")

    category_ids = {c["id"] for c in data["categories"]}
    image_sizes: dict[int, tuple[int, int]] = {}
    for img in data["images"]:
        for key in ("id", "file_name", "width", "height"):
            if key not in img:
                errors.append(f"image {img.get('id')} lacks '{key}'")
        if img["id"] in image_sizes:
            errors.append(f"duplicate image id {img['id']}")
        image_sizes[img["id"]] = (img["width"], img["height"])
        file_path = image_dir / img["file_name"]
        if not file_path.exists():
            errors.append(f"missing file {img['file_name']}")
            continue
        with Image.open(file_path) as handle:
            if handle.size != (img["width"], img["height"]):
                errors.append(f"size mismatch for {img['file_name']}")

    seen_ann_ids: set[int] = set()
    for ann in data["annotations"]:
        ann_id = ann.get("id")
        if ann_id in seen_ann_ids:
            errors.append(f"duplicate annotation id {ann_id}")
        seen_ann_ids.add(ann_id)
        if ann.get("image_id") not in image_sizes:
            errors.append(f"ann {ann_id}: unknown image_id")
            continue
        if ann.get("category_id") not in category_ids:
            errors.append(f"ann {ann_id}: unknown category_id")
        bbox = ann.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            errors.append(f"ann {ann_id}: bbox must be [x, y, w, h]")
            continue
        x, y, w, h = bbox
        img_w, img_h = image_sizes[ann["image_id"]]
        if w <= 0 or h <= 0:
            errors.append(f"ann {ann_id}: non-positive box size")
        if x < 0 or y < 0 or x + w > img_w + 0.01 or y + h > img_h + 0.01:
            errors.append(f"ann {ann_id}: box outside image bounds")
        if abs(ann.get("area", -1) - w * h) > max(1.0, 0.01 * w * h):
            errors.append(f"ann {ann_id}: area != w*h")
        if ann.get("iscrowd") not in (0, 1):
            errors.append(f"ann {ann_id}: iscrowd must be 0 or 1")
        if not isinstance(ann.get("segmentation"), list):
            errors.append(f"ann {ann_id}: segmentation must be a list")

    if errors:
        preview = "\n  - ".join(errors[:10])
        raise ValueError(
            f"COCO validation failed with {len(errors)} problem(s):"
            f"\n  - {preview}")

    COCO(str(path))  # final check with the reference COCO API
    LOGGER.info("COCO validation passed: %d images, %d annotations, "
                "%d categories", len(data["images"]),
                len(data["annotations"]), len(data["categories"]))


# --------------------------------------------------------------------------
# Visual sanity check
# --------------------------------------------------------------------------
def save_overlays(coco: dict, image_dir: Path, out_dir: Path) -> None:
    """Draw boxes on a few images so you can eyeball label quality."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    colors = {1: (0, 200, 0), 2: (0, 120, 255), 3: (255, 80, 80)}
    by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    for img in coco["images"][:NUM_OVERLAYS]:
        canvas = cv2.imread(str(image_dir / img["file_name"]))
        for ann in by_image.get(img["id"], []):
            x, y, w, h = (int(round(v)) for v in ann["bbox"])
            color = colors.get(ann["category_id"], (255, 255, 255))
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
            cv2.putText(canvas, names[ann["category_id"]], (x, max(20, y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imwrite(str(out_dir / f"overlay_{img['file_name']}"), canvas)
    LOGGER.info("Saved %d overlay images to %s",
                min(NUM_OVERLAYS, len(coco["images"])), out_dir)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-images", type=int, default=220,
                        help="images to scrape (extra margin because some "
                             "get dropped for having no detections)")
    parser.add_argument("--min-images", type=int, default=150,
                        help="minimum labeled images required")
    parser.add_argument("--skip-scrape", action="store_true",
                        help="reuse images already in data/raw_images")
    parser.add_argument("--show-browser", action="store_true",
                        help="run Chromium with a visible window")
    return parser.parse_args()


def main() -> int:
    """Run scrape -> annotate -> validate."""
    setup_logging()
    args = parse_args()

    if not args.skip_scrape:
        scrape_images(args.target_images, headless=not args.show_browser)

    image_paths = sorted(RAW_DIR.glob("*.jpg"))
    if not image_paths:
        LOGGER.error("No images found in %s", RAW_DIR)
        return 1
    LOGGER.info("Found %d images to annotate", len(image_paths))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    annotator = GroundingDinoAnnotator(MODEL_ID, device)
    coco, scores = build_coco(annotator, image_paths)

    ANN_PATH.parent.mkdir(parents=True, exist_ok=True)
    ANN_PATH.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    SCORES_PATH.write_text(json.dumps(scores), encoding="utf-8")
    LOGGER.info("Wrote %s", ANN_PATH)

    validate_coco(ANN_PATH, RAW_DIR)
    save_overlays(coco, RAW_DIR, OVERLAY_DIR)

    if len(coco["images"]) < args.min_images:
        LOGGER.warning(
            "Only %d labeled images (< %d). Re-run with a larger "
            "--target-images value.", len(coco["images"]), args.min_images)
        return 2
    LOGGER.info("Phase 1 complete. You can proceed to Phase 2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
