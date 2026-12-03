"""Custom PyTorch dataset for COCO JSON with geometry-safe OpenCV transforms.

Every geometric operation (letterbox resize + random affine) is composed
into ONE 3x3 matrix in continuous pixel coordinates. The same matrix is
used to warp the image and to transform the annotation polygons, so boxes
and masks can never drift apart from the pixels.

Usage
    python dataset.py            # runs the geometry self-tests
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger("dataset")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = 114          # grey letterbox padding
MIN_BOX_SIDE = 2.0       # pixels; smaller boxes are dropped
MAX_AUG_TRIES = 5        # redraws if every object leaves the frame


@dataclass(frozen=True)
class AugmentConfig:
    """Ranges for the random affine augmentation."""

    rotate_deg: float = 15.0
    scale_range: tuple[float, float] = (0.8, 1.2)
    translate_frac: float = 0.10
    shear_deg: float = 5.0
    hflip_p: float = 0.5
    vflip_p: float = 0.2
    color_jitter: bool = True
    min_visibility: float = 0.35   # visible fraction needed to keep a box


# --------------------------------------------------------------------------
# Geometry helpers (all matrices are 3x3, continuous pixel coordinates)
# --------------------------------------------------------------------------
def _translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def letterbox_matrix(height: int, width: int, size: int) -> np.ndarray:
    """Scale to fit a size x size canvas and centre (aspect preserved)."""
    scale = size / max(height, width)
    tx = (size - width * scale) / 2.0
    ty = (size - height * scale) / 2.0
    return np.array([[scale, 0, tx], [0, scale, ty], [0, 0, 1]],
                    dtype=np.float64)


def random_affine_matrix(rng: np.random.Generator, size: int,
                         cfg: AugmentConfig) -> np.ndarray:
    """Random flip/shear/rotate/scale/translate about the canvas centre."""
    angle = np.deg2rad(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    scale = rng.uniform(*cfg.scale_range)
    shear = np.deg2rad(rng.uniform(-cfg.shear_deg, cfg.shear_deg))
    shift = rng.uniform(-cfg.translate_frac, cfg.translate_frac, 2) * size
    flip_x = -1.0 if rng.random() < cfg.hflip_p else 1.0
    flip_y = -1.0 if rng.random() < cfg.vflip_p else 1.0

    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    shear_m = np.array([[1, np.tan(shear), 0], [0, 1, 0], [0, 0, 1]])
    scale_flip = np.diag([scale * flip_x, scale * flip_y, 1.0])

    centre = size / 2.0
    return (_translation(centre + shift[0], centre + shift[1])
            @ rotation @ shear_m @ scale_flip
            @ _translation(-centre, -centre))


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine matrix to an (N, 2) array of points."""
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def apply_geometry(image: np.ndarray, matrix: np.ndarray,
                   size: int) -> np.ndarray:
    """Warp `image` with a continuous-coordinate matrix onto size x size.

    Large images are first shrunk with INTER_AREA (avoids aliasing); the
    matrix is corrected for that pre-shrink. OpenCV addresses pixel
    centres at integer indices while COCO boxes use continuous edges, so
    the matrix is conjugated by a half-pixel shift before warping.
    """
    height, width = image.shape[:2]
    if max(height, width) > 2 * size:
        pre = 2.0 * size / max(height, width)
        new_w, new_h = max(1, round(width * pre)), max(1, round(height * pre))
        image = cv2.resize(image, (new_w, new_h),
                           interpolation=cv2.INTER_AREA)
        matrix = matrix @ np.diag([width / new_w, height / new_h, 1.0])
    index_matrix = _translation(-0.5, -0.5) @ matrix @ _translation(0.5, 0.5)
    return cv2.warpAffine(
        image, index_matrix[:2], (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(PAD_VALUE,) * 3)


def rasterize(polygons: list[np.ndarray], size: int) -> np.ndarray:
    """Fill polygons (continuous coords) into a binary size x size mask."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for poly in polygons:
        pts = np.round((poly - 0.5) * 16.0).astype(np.int32)
        cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1,
                     lineType=cv2.LINE_8, shift=4)
    return mask


def clip_polygon(poly, size):
    """Clip a polygon to the square [0, size] x [0, size] (Sutherland-Hodgman)."""
    points = [p for p in poly]
    for axis, bound, keep_greater in ((0, 0.0, True), (0, size, False),
                                      (1, 0.0, True), (1, size, False)):
        if not points:
            break
        clipped = []
        for i, cur in enumerate(points):
            prev = points[i - 1]
            if keep_greater:
                cur_in, prev_in = cur[axis] >= bound, prev[axis] >= bound
            else:
                cur_in, prev_in = cur[axis] <= bound, prev[axis] <= bound
            if cur_in != prev_in:
                t = (bound - prev[axis]) / (cur[axis] - prev[axis])
                clipped.append(prev + t * (cur - prev))
            if cur_in:
                clipped.append(cur)
        points = clipped
    return np.array(points, dtype=np.float64).reshape(-1, 2)


def polygon_area(poly):
    """Shoelace area of an (N, 2) polygon."""
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1))
                           - np.dot(y, np.roll(x, -1))))


def transform_annotations(records, matrix, size, min_visibility):
    """Transform polygons, clip them to the frame, drop invisible objects."""
    kept = []
    for record in records:
        polys = [transform_points(matrix, p) for p in record["polygons"]]
        full_area = sum(polygon_area(p) for p in polys)
        clipped = [clip_polygon(p, float(size)) for p in polys]
        clipped = [p for p in clipped if len(p) >= 3]
        if full_area <= 0 or not clipped:
            continue
        visible_area = sum(polygon_area(p) for p in clipped)
        if visible_area / full_area < min_visibility:
            continue
        pts = np.concatenate(clipped, axis=0)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        if x2 - x1 < MIN_BOX_SIDE or y2 - y1 < MIN_BOX_SIDE:
            continue
        kept.append({
            "label": record["label"],
            "polygons": clipped,
            "box": np.array([x1, y1, x2, y2], dtype=np.float32),
        })
    return kept


def box_iou_np(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return float(inter / union) if union > 0 else 0.0


# --------------------------------------------------------------------------
# Tensor conversion / visualisation helpers
# --------------------------------------------------------------------------
def to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    """uint8 HWC RGB -> normalised float32 CHW tensor."""
    arr = image_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Normalised CHW tensor -> uint8 HWC RGB (for logging/visualising)."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def draw_boxes(image_rgb: np.ndarray, boxes: np.ndarray,
               labels: np.ndarray, class_names: list[str]) -> np.ndarray:
    """Return a copy of the image with labelled boxes drawn on it."""
    canvas = np.ascontiguousarray(image_rgb.copy())
    palette = [(0, 200, 0), (255, 140, 0), (60, 120, 255), (220, 40, 40)]
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        color = palette[int(label) % len(palette)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, class_names[int(label)], (x1 + 2, max(12, y1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return canvas


def collate_fn(batch: list[tuple[torch.Tensor, dict]]):
    """Stack images; keep per-image targets as a list (variable #boxes)."""
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class CocoDetectionDataset(Dataset):
    """Reads COCO JSON directly (no pycocotools) and yields tensors.

    Each item is ``(image, target)``:
        image  : float32 (3, S, S), ImageNet-normalised
        target : dict with
            boxes    float32 (N, 4)  xyxy pixels on the S x S canvas
            labels   int64   (N,)    contiguous class index 0..C-1
            masks    uint8   (N, S, S)
            image_id int64   scalar
            orig_size int64  (2,)    original (height, width)
            matrix   float32 (3, 3)  original -> canvas transform
    """

    def __init__(self, ann_path: Path | str, image_dir: Path | str,
                 img_size: int = 320, train: bool = True,
                 image_ids: list[int] | None = None,
                 aug: AugmentConfig | None = None, seed: int = 0,
                 return_masks: bool = True) -> None:
        data = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        self.image_dir = Path(image_dir)
        self.img_size = img_size
        self.train = train
        self.aug = aug or AugmentConfig()
        self.seed = seed
        self.return_masks = return_masks
        self.epoch = 0

        categories = sorted(data["categories"], key=lambda c: c["id"])
        self.class_names = [c["name"] for c in categories]
        self.cat_to_idx = {c["id"]: i for i, c in enumerate(categories)}
        self.images = {img["id"]: img for img in data["images"]}

        self.records: dict[int, list[dict]] = {i: [] for i in self.images}
        skipped = 0
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0) == 1 or ann["image_id"] not in self.images:
                skipped += 1
                continue
            self.records[ann["image_id"]].append({
                "label": self.cat_to_idx[ann["category_id"]],
                "polygons": self._polygons_from_ann(ann),
            })
        if skipped:
            LOGGER.warning("Skipped %d crowd/orphan annotations", skipped)

        all_ids = sorted(self.images)
        self.image_ids = sorted(image_ids) if image_ids is not None else all_ids

    @staticmethod
    def _polygons_from_ann(ann: dict) -> list[np.ndarray]:
        """Polygons from 'segmentation'; fall back to the bbox rectangle."""
        seg = ann.get("segmentation")
        polys = []
        if isinstance(seg, list):
            polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2)
                     for p in seg if len(p) >= 6]
        if not polys:
            x, y, w, h = ann["bbox"]
            polys = [np.array([[x, y], [x + w, y], [x + w, y + h],
                               [x, y + h]], dtype=np.float64)]
        return polys

    def set_epoch(self, epoch: int) -> None:
        """Change the augmentation stream (call once per epoch)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def _jitter(self, image: np.ndarray, rng: np.random.Generator):
        alpha = rng.uniform(0.8, 1.2)
        beta = rng.uniform(-20, 20)
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
        image_id = self.image_ids[index]
        info = self.images[image_id]
        path = self.image_dir / info["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        size = self.img_size

        base = letterbox_matrix(height, width, size)
        records = self.records[image_id]
        rng = np.random.default_rng((self.seed, self.epoch, index))

        chosen = None
        if self.train:
            for _ in range(MAX_AUG_TRIES):
                candidate = random_affine_matrix(rng, size, self.aug) @ base
                kept = transform_annotations(
                    records, candidate, size, self.aug.min_visibility)
                if kept:
                    chosen = (candidate, kept)
                    break
        if chosen is None:
            chosen = (base, transform_annotations(
                records, base, size, self.aug.min_visibility))
        matrix, kept = chosen

        warped = apply_geometry(image, matrix, size)
        if self.train and self.aug.color_jitter:
            warped = self._jitter(warped, rng)

        boxes = np.array([k["box"] for k in kept],
                         dtype=np.float32).reshape(-1, 4)
        labels = np.array([k["label"] for k in kept], dtype=np.int64)
        if self.return_masks and kept:
            masks = np.stack([rasterize(k["polygons"], size) for k in kept])
        else:
            masks = np.zeros((len(kept), size, size), dtype=np.uint8)

        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "masks": torch.from_numpy(masks),
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
            "matrix": torch.from_numpy(matrix.astype(np.float32)),
        }
        return to_tensor(warped), target


# --------------------------------------------------------------------------
# Splits and loaders
# --------------------------------------------------------------------------
def split_image_ids(image_ids: list[int], val_fraction: float,
                    seed: int) -> tuple[list[int], list[int]]:
    """Reproducible train/val split of image ids."""
    ids = np.array(sorted(image_ids))
    order = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val_ids = sorted(ids[order[:n_val]].tolist())
    train_ids = sorted(ids[order[n_val:]].tolist())
    return train_ids, val_ids


def _worker_init(_: int) -> None:
    cv2.setNumThreads(0)


def create_dataloaders(ann_path: Path | str, image_dir: Path | str,
                       img_size: int = 320, batch_size: int = 16,
                       val_fraction: float = 0.2, seed: int = 42,
                       num_workers: int = 0,
                       aug: AugmentConfig | None = None):
    """Build (train_loader, val_loader, train_set, val_set)."""
    probe = CocoDetectionDataset(ann_path, image_dir, img_size, train=False)
    train_ids, val_ids = split_image_ids(probe.image_ids, val_fraction, seed)
    train_set = CocoDetectionDataset(ann_path, image_dir, img_size, True,
                                     train_ids, aug, seed)
    val_set = CocoDetectionDataset(ann_path, image_dir, img_size, False,
                                   val_ids, aug, seed)
    generator = torch.Generator().manual_seed(seed)
    common = {"collate_fn": collate_fn, "num_workers": num_workers,
              "worker_init_fn": _worker_init}
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=generator, drop_last=False, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            **common)
    return train_loader, val_loader, train_set, val_set


# --------------------------------------------------------------------------
# Self-tests: prove boxes and masks follow the pixels
# --------------------------------------------------------------------------
def synthetic_geometry_test(size: int = 320, trials: int = 300,
                            seed: int = 0) -> bool:
    """White rectangle on black: the warped pixels must match the box."""
    rng = np.random.default_rng(seed)
    cfg = AugmentConfig()
    height, width = 480, 640
    x1, y1, x2, y2 = 200, 150, 440, 330
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[y1:y2, x1:x2] = 255
    polygon = [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                        dtype=np.float64)]
    records = [{"label": 0, "polygons": polygon}]
    base = letterbox_matrix(height, width, size)

    box_ious, mask_ious, used = [], [], 0
    for _ in range(trials):
        matrix = random_affine_matrix(rng, size, cfg) @ base
        kept = transform_annotations(records, matrix, size,
                                     cfg.min_visibility)
        if not kept:
            continue
        warped = apply_geometry(image, matrix, size)
        white = warped[..., 0] > 127
        ys, xs = np.nonzero(white)
        if len(xs) == 0:
            return False
        region = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                          dtype=np.float32)
        mask = rasterize(kept[0]["polygons"], size).astype(bool)
        inter = np.logical_and(mask, white).sum()
        union = np.logical_or(mask, white).sum()
        box_ious.append(box_iou_np(region, kept[0]["box"]))
        mask_ious.append(inter / union)
        used += 1

    mean_box, mean_mask = float(np.mean(box_ious)), float(np.mean(mask_ious))
    worst_box, worst_mask = min(box_ious), min(mask_ious)
    LOGGER.info("Synthetic test: %d/%d trials kept an object", used, trials)
    LOGGER.info("  box  IoU mean %.4f worst %.4f", mean_box, worst_box)
    LOGGER.info("  mask IoU mean %.4f worst %.4f", mean_mask, worst_mask)
    return worst_box > 0.90 and worst_mask > 0.90 and mean_box > 0.97


def real_data_test(ann_path: Path, image_dir: Path, size: int,
                   limit: int = 60) -> bool:
    """On real data: boxes inside frame and equal to their mask extents."""
    dataset = CocoDetectionDataset(ann_path, image_dir, size, train=True)
    ok = True
    counts = np.zeros(len(dataset.class_names), dtype=int)
    for index in range(min(limit, len(dataset))):
        image, target = dataset[index]
        boxes = target["boxes"].numpy()
        if not torch.isfinite(image).all():
            LOGGER.error("Non-finite pixels in sample %d", index)
            ok = False
        if boxes.size and (boxes.min() < -1e-3 or boxes.max() > size + 1e-3):
            LOGGER.error("Box outside canvas in sample %d", index)
            ok = False
        for box, mask, label in zip(boxes, target["masks"].numpy(),
                                    target["labels"].numpy()):
            counts[int(label)] += 1
            ys, xs = np.nonzero(mask)
            if len(xs) == 0:
                continue
            extent = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                              dtype=np.float32)
            if np.abs(extent - box).max() > 1.5:
                LOGGER.error("Mask/box mismatch in sample %d: box %s mask %s", index, box.round(1), extent)
                ok = False
    LOGGER.info("Real-data test over %d images; boxes per class: %s",
                min(limit, len(dataset)),
                dict(zip(dataset.class_names, counts.tolist())))
    return ok


def save_augmentation_grid(ann_path: Path, image_dir: Path, size: int,
                           out_path: Path, count: int = 8) -> None:
    """Save a contact sheet of augmented samples with their boxes."""
    dataset = CocoDetectionDataset(ann_path, image_dir, size, train=True)
    tiles = []
    for index in range(min(count, len(dataset))):
        image, target = dataset[index]
        tile = draw_boxes(denormalize(image), target["boxes"].numpy(),
                          target["labels"].numpy(), dataset.class_names)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(np.vstack(rows),
                                            cv2.COLOR_RGB2BGR))
    LOGGER.info("Saved augmentation preview to %s", out_path)


def main() -> int:
    """Run all self-tests and write a visual preview."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann", type=Path,
                        default=Path("data/annotations/instances.json"))
    parser.add_argument("--images", type=Path,
                        default=Path("data/raw_images"))
    parser.add_argument("--img-size", type=int, default=320)
    args = parser.parse_args()

    results = {
        "synthetic geometry": synthetic_geometry_test(args.img_size),
        "real data": real_data_test(args.ann, args.images, args.img_size),
    }
    save_augmentation_grid(args.ann, args.images, args.img_size,
                           Path("data/augment_check.jpg"))
    for name, passed in results.items():
        LOGGER.info("%-20s %s", name, "PASS" if passed else "FAIL")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
