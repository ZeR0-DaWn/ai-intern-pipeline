"""Phase 2: train a from-scratch CNN object detector on the COCO dataset.

Components (all written by hand, no Trainer wrappers, no pre-built backbone)
    * DetectionNet     residual CNN + lateral skip (stride-16 grid output)
    * DetectionLoss    focal objectness + GIoU box + BCE class loss
    * training loop    zero_grad / backward / grad-clip / step / scheduler
    * EarlyStopping    stops when the monitored metric stops improving
    * mAP@0.5          own implementation (no external evaluator)
    * TensorBoard      loss/metric curves + augmented sample images

Usage
    python train.py --epochs 2      # quick smoke test
    python train.py                 # full run
    tensorboard --logdir runs       # in another terminal
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from torchvision.ops import batched_nms, box_iou

from dataset import (create_dataloaders, denormalize, draw_boxes)

LOGGER = logging.getLogger("train")
BOX_PARAMS = 5  # objectness + (tx, ty, tw, th)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    """Conv2d (no bias) -> BatchNorm -> SiLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, act: bool = True) -> None:
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2,
                      bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, 3)
        self.conv2 = ConvBNAct(channels, channels, 3, act=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


def make_stage(in_ch: int, out_ch: int, blocks: int) -> nn.Sequential:
    """Strided downsampling conv followed by residual blocks."""
    layers: list[nn.Module] = [ConvBNAct(in_ch, out_ch, 3, stride=2)]
    layers += [ResidualBlock(out_ch) for _ in range(blocks)]
    return nn.Sequential(*layers)


class DetectionNet(nn.Module):
    """Residual CNN with one lateral skip, predicting a stride-16 grid.

    Output shape: (B, G, G, 5 + num_classes) of raw logits where
    G = img_size / 16 and the channels are
    [objectness, tx, ty, tw, th, class logits...].
    """

    stride = 16

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            ConvBNAct(3, 32, kernel=5, stride=2),     # /2
            ConvBNAct(32, 32, kernel=3),
        )
        self.stage1 = make_stage(32, 64, blocks=1)    # /4
        self.stage2 = make_stage(64, 128, blocks=2)   # /8
        self.stage3 = make_stage(128, 192, blocks=2)  # /16  (C4)
        self.stage4 = make_stage(192, 256, blocks=2)  # /32  (C5)

        self.reduce = ConvBNAct(256, 128, kernel=1)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse = nn.Sequential(
            ConvBNAct(128 + 192, 192, kernel=3),
            ResidualBlock(192),
        )
        self.head_conv = ConvBNAct(192, 192, kernel=3)
        self.head_out = nn.Conv2d(192, BOX_PARAMS + num_classes, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.head_out.weight, std=0.01)
        nn.init.zeros_(self.head_out.bias)
        # Prior probability 0.01 for objectness keeps early loss stable.
        with torch.no_grad():
            self.head_out.bias[0] = -math.log((1 - 0.01) / 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        c4 = self.stage3(x)
        c5 = self.stage4(c4)
        top_down = self.upsample(self.reduce(c5))
        fused = self.fuse(torch.cat([top_down, c4], dim=1))
        out = self.head_out(self.head_conv(fused))
        return out.permute(0, 2, 3, 1).contiguous()


# --------------------------------------------------------------------------
# Box decoding, target assignment and loss
# --------------------------------------------------------------------------
def decode_boxes(preds: torch.Tensor, stride: int) -> torch.Tensor:
    """Raw head output (B, G, G, D) -> xyxy boxes (B, G, G, 4) in pixels."""
    grid = preds.shape[1]
    ys, xs = torch.meshgrid(
        torch.arange(grid, device=preds.device),
        torch.arange(grid, device=preds.device), indexing="ij")
    cx = (xs + 2.0 * torch.sigmoid(preds[..., 1]) - 0.5) * stride
    cy = (ys + 2.0 * torch.sigmoid(preds[..., 2]) - 0.5) * stride
    width = torch.exp(preds[..., 3].clamp(-4.0, 4.0)) * stride
    height = torch.exp(preds[..., 4].clamp(-4.0, 4.0)) * stride
    return torch.stack([cx - width / 2, cy - height / 2,
                        cx + width / 2, cy + height / 2], dim=-1)


def build_targets(targets: list[dict], grid: int, stride: int,
                  device: torch.device):
    """Assign each ground-truth box to the cell holding its centre plus
    the nearest horizontal and vertical neighbour cells (YOLOv5 style).

    Returns index tensors (batch, row, col), class ids and target boxes.
    """
    batch_idx, rows, cols, classes, boxes = [], [], [], [], []
    for b, target in enumerate(targets):
        gt_boxes = target["boxes"].numpy()
        gt_labels = target["labels"].numpy()
        for box, label in zip(gt_boxes, gt_labels):
            cx = (box[0] + box[2]) / 2.0 / stride
            cy = (box[1] + box[3]) / 2.0 / stride
            col = min(max(int(math.floor(cx)), 0), grid - 1)
            row = min(max(int(math.floor(cy)), 0), grid - 1)
            frac_x, frac_y = cx - col, cy - row
            cells = [
                (row, col),
                (row, col - 1 if frac_x < 0.5 else col + 1),
                (row - 1 if frac_y < 0.5 else row + 1, col),
            ]
            for r, c in cells:
                if 0 <= r < grid and 0 <= c < grid:
                    batch_idx.append(b)
                    rows.append(r)
                    cols.append(c)
                    classes.append(int(label))
                    boxes.append(box)
    if not batch_idx:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return (empty, empty, empty, empty,
                torch.zeros((0, 4), device=device))
    return (
        torch.tensor(batch_idx, dtype=torch.long, device=device),
        torch.tensor(rows, dtype=torch.long, device=device),
        torch.tensor(cols, dtype=torch.long, device=device),
        torch.tensor(classes, dtype=torch.long, device=device),
        torch.tensor(np.stack(boxes), dtype=torch.float32, device=device),
    )


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor,
                          alpha: float = 0.25,
                          gamma: float = 2.0) -> torch.Tensor:
    """Element-wise focal loss (Lin et al.) on logits."""
    bce = F.binary_cross_entropy_with_logits(logits, targets,
                                             reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * (1.0 - p_t) ** gamma * bce


def giou_loss(pred: torch.Tensor, target: torch.Tensor,
              eps: float = 1e-7) -> torch.Tensor:
    """1 - GIoU for xyxy boxes of shape (N, 4)."""
    inter_w = (torch.min(pred[:, 2], target[:, 2])
               - torch.max(pred[:, 0], target[:, 0])).clamp(min=0)
    inter_h = (torch.min(pred[:, 3], target[:, 3])
               - torch.max(pred[:, 1], target[:, 1])).clamp(min=0)
    inter = inter_w * inter_h
    area_p = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_t = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = area_p + area_t - inter + eps
    iou = inter / union
    enclose_w = torch.max(pred[:, 2], target[:, 2]) - torch.min(
        pred[:, 0], target[:, 0])
    enclose_h = torch.max(pred[:, 3], target[:, 3]) - torch.min(
        pred[:, 1], target[:, 1])
    enclose = enclose_w * enclose_h + eps
    giou = iou - (enclose - union) / enclose
    return 1.0 - giou


class DetectionLoss(nn.Module):
    """Focal objectness + GIoU box regression + BCE multi-label class."""

    def __init__(self, num_classes: int, stride: int,
                 w_obj: float = 1.0, w_box: float = 5.0,
                 w_cls: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stride = stride
        self.w_obj, self.w_box, self.w_cls = w_obj, w_box, w_cls

    def forward(self, preds: torch.Tensor, targets: list[dict]):
        device = preds.device
        grid = preds.shape[1]
        b_idx, rows, cols, classes, gt_boxes = build_targets(
            targets, grid, self.stride, device)
        num_pos = max(int(b_idx.numel()), 1)

        obj_target = torch.zeros(preds.shape[:3], device=device)
        obj_target[b_idx, rows, cols] = 1.0
        loss_obj = focal_bce_with_logits(
            preds[..., 0], obj_target).sum() / num_pos

        if b_idx.numel() > 0:
            pos = preds[b_idx, rows, cols]                    # (N, D)
            pred_boxes = decode_boxes(preds, self.stride)[b_idx, rows, cols]
            loss_box = giou_loss(pred_boxes, gt_boxes).sum() / num_pos
            cls_target = F.one_hot(classes, self.num_classes).float()
            loss_cls = F.binary_cross_entropy_with_logits(
                pos[:, BOX_PARAMS:], cls_target,
                reduction="sum") / num_pos
        else:
            loss_box = preds.sum() * 0.0
            loss_cls = preds.sum() * 0.0

        total = (self.w_obj * loss_obj + self.w_box * loss_box
                 + self.w_cls * loss_cls)
        parts = {"obj": loss_obj.detach(), "box": loss_box.detach(),
                 "cls": loss_cls.detach()}
        return total, parts


# --------------------------------------------------------------------------
# Inference helpers and mAP@0.5
# --------------------------------------------------------------------------
@torch.no_grad()
def decode_predictions(preds: torch.Tensor, stride: int,
                       score_thresh: float = 0.05, nms_iou: float = 0.5,
                       max_det: int = 100) -> list[dict]:
    """Raw output -> per-image detections after score filter + NMS."""
    boxes = decode_boxes(preds, stride)
    obj = torch.sigmoid(preds[..., 0:1])
    cls = torch.sigmoid(preds[..., BOX_PARAMS:])
    scores = obj * cls                                    # (B, G, G, C)
    size = preds.shape[1] * stride
    results = []
    for b in range(preds.shape[0]):
        flat_boxes = boxes[b].reshape(-1, 4).clamp(0, size)
        flat_scores = scores[b].reshape(-1, scores.shape[-1])
        cell_idx, cls_idx = torch.nonzero(
            flat_scores > score_thresh, as_tuple=True)
        det_scores = flat_scores[cell_idx, cls_idx]
        det_boxes = flat_boxes[cell_idx]
        if det_scores.numel() > 1000:
            top = det_scores.topk(1000).indices
            det_scores, det_boxes, cls_idx = (
                det_scores[top], det_boxes[top], cls_idx[top])
        if det_scores.numel() > 0:
            keep = batched_nms(det_boxes, det_scores, cls_idx,
                               nms_iou)[:max_det]
            det_scores, det_boxes, cls_idx = (
                det_scores[keep], det_boxes[keep], cls_idx[keep])
        results.append({"boxes": det_boxes.cpu(), "scores": det_scores.cpu(),
                        "labels": cls_idx.cpu()})
    return results


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated average precision (Pascal VOC 2010+)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map(detections: list[dict], ground_truths: list[dict],
                num_classes: int, iou_thr: float = 0.5):
    """Mean AP over classes that have ground truth. Returns (mAP, APs)."""
    aps: list[float] = []
    for cls in range(num_classes):
        gts = [g["boxes"][g["labels"] == cls] for g in ground_truths]
        n_gt = sum(len(g) for g in gts)
        if n_gt == 0:
            aps.append(float("nan"))
            continue
        dets = []
        for img_i, det in enumerate(detections):
            mask = det["labels"] == cls
            for box, score in zip(det["boxes"][mask], det["scores"][mask]):
                dets.append((float(score), img_i, box))
        dets.sort(key=lambda item: -item[0])
        matched = [torch.zeros(len(g), dtype=torch.bool) for g in gts]
        tp = np.zeros(len(dets))
        fp = np.zeros(len(dets))
        for k, (_, img_i, box) in enumerate(dets):
            if len(gts[img_i]) == 0:
                fp[k] = 1
                continue
            ious = box_iou(box.unsqueeze(0), gts[img_i])[0]
            best = int(ious.argmax())
            if ious[best] >= iou_thr and not matched[img_i][best]:
                tp[k] = 1
                matched[img_i][best] = True
            else:
                fp[k] = 1
        tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
        recall = tp_cum / n_gt
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(voc_ap(recall, precision))
    valid = [a for a in aps if not math.isnan(a)]
    return (float(np.mean(valid)) if valid else 0.0), aps


# --------------------------------------------------------------------------
# Training utilities
# --------------------------------------------------------------------------
class EarlyStopping:
    """Stop when a monitored value has not improved for `patience` epochs."""

    def __init__(self, patience: int, min_delta: float = 0.0,
                 min_epochs: int = 0, mode: str = "max") -> None:
        self.patience, self.min_delta = patience, min_delta
        self.min_epochs, self.mode = min_epochs, mode
        self.best = -math.inf if mode == "max" else math.inf
        self.counter = 0
        self.improved = False

    def step(self, value: float, epoch: int) -> bool:
        """Record a value; return True when training should stop."""
        if self.mode == "max":
            self.improved = value > self.best + self.min_delta
        else:
            self.improved = value < self.best - self.min_delta
        if self.improved:
            self.best, self.counter = value, 0
        else:
            self.counter += 1
        return self.counter >= self.patience and epoch >= self.min_epochs


def set_seed(seed: int) -> None:
    """Seed every RNG and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_grid(tiles: list[np.ndarray], cols: int = 4) -> np.ndarray:
    """Tile equally sized HWC images into one contact sheet."""
    tiles = list(tiles)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    grad_clip: float) -> dict:
    """One pass over the training set with manual backprop."""
    model.train()
    sums = {"loss": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0}
    grad_norm_sum, seen, steps = 0.0, 0, 0
    use_amp = scaler.is_enabled()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            preds = model(images)
        loss, parts = criterion(preds.float(), targets)
        if not torch.isfinite(loss):
            LOGGER.warning("Non-finite loss; skipping this batch")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        batch = images.shape[0]
        seen += batch
        steps += 1
        grad_norm_sum += float(grad_norm)
        sums["loss"] += float(loss.detach()) * batch
        for key in ("obj", "box", "cls"):
            sums[key] += float(parts[key]) * batch
    result = {key: value / max(seen, 1) for key, value in sums.items()}
    result["grad_norm"] = grad_norm_sum / max(steps, 1)
    return result


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int,
             stride: int) -> dict:
    """Validation loss and mAP@0.5 (no gradients, eval mode)."""
    model.eval()
    sums = {"loss": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0}
    seen = 0
    detections, truths = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        preds = model(images).float()
        loss, parts = criterion(preds, targets)
        batch = images.shape[0]
        seen += batch
        sums["loss"] += float(loss) * batch
        for key in ("obj", "box", "cls"):
            sums[key] += float(parts[key]) * batch
        detections.extend(decode_predictions(preds, stride))
        truths.extend({"boxes": t["boxes"], "labels": t["labels"]}
                      for t in targets)
    result = {key: value / max(seen, 1) for key, value in sums.items()}
    result["map50"], result["ap_per_class"] = compute_map(
        detections, truths, num_classes)
    return result


def log_augmented_samples(writer, train_set, epoch: int,
                          class_names: list[str], count: int = 8) -> None:
    """Log freshly augmented training images (with boxes) to TensorBoard."""
    train_set.set_epoch(epoch)
    tiles = []
    for idx in range(min(count, len(train_set))):
        image, target = train_set[idx]
        tiles.append(draw_boxes(denormalize(image),
                                target["boxes"].numpy(),
                                target["labels"].numpy(), class_names))
    writer.add_image("train/augmented_samples", make_grid(tiles), epoch,
                     dataformats="HWC")


@torch.no_grad()
def render_predictions(model, dataset, device, stride: int,
                       class_names: list[str], conf: float = 0.3,
                       count: int = 8) -> np.ndarray:
    """Draw model predictions on validation images."""
    model.eval()
    tiles = []
    for idx in range(min(count, len(dataset))):
        image, _ = dataset[idx]
        raw = model(image.unsqueeze(0).to(device)).float()
        det = decode_predictions(raw, stride, score_thresh=conf)[0]
        tiles.append(draw_boxes(denormalize(image), det["boxes"].numpy(),
                                det["labels"].numpy(), class_names))
    return make_grid(tiles)


def save_checkpoint(path: Path, model, epoch: int, metrics: dict,
                    class_names: list[str], args) -> None:
    """Persist weights plus everything needed to rebuild the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "class_names": class_names,
        "img_size": args.img_size,
    }, path)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann", type=Path,
                        default=Path("data/annotations/instances.json"))
    parser.add_argument("--images", type=Path,
                        default=Path("data/raw_images"))
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true",
                        help="mixed precision (CUDA only)")
    parser.add_argument("--log-images-every", type=int, default=5,
                        help="epochs between validation-prediction images")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("logs"))
    return parser.parse_args()


def main() -> int:
    """Train, validate, early-stop and report."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    args = parse_args()
    if args.img_size % 32:
        LOGGER.error("--img-size must be divisible by 32")
        return 1
    if args.warmup_epochs < 1:
        LOGGER.error("--warmup-epochs must be >= 1")
        return 1

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    LOGGER.info("Device: %s%s", device,
                f" ({torch.cuda.get_device_name(0)})"
                if device.type == "cuda" else "")

    train_loader, val_loader, train_set, val_set = create_dataloaders(
        args.ann, args.images, args.img_size, args.batch_size,
        args.val_fraction, args.seed, args.num_workers)
    train_set.return_masks = False   # masks are not needed for training
    val_set.return_masks = False
    class_names = train_set.class_names
    num_classes = len(class_names)
    LOGGER.info("Train images: %d | Val images: %d | Classes: %s",
                len(train_set), len(val_set), class_names)

    model = DetectionNet(num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("Model parameters: %.2f M", n_params / 1e6)
    criterion = DetectionLoss(num_classes, model.stride)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1,
                      total_iters=args.warmup_epochs)
    cosine = CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - args.warmup_epochs),
        eta_min=args.lr * 0.01)
    scheduler = SequentialLR(optimizer, [warmup, cosine],
                             milestones=[args.warmup_epochs])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(args.patience, min_delta=1e-3,
                            min_epochs=args.min_epochs, mode="max")

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=str(args.log_dir / run_name))
    writer.add_text("config", json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=2))
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_dir / "training_metrics.jsonl"
    metrics_file = metrics_path.open("w", encoding="utf-8")
    best_path = args.out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_set.set_epoch(epoch)
        train_stats = train_one_epoch(model, train_loader, criterion,
                                      optimizer, scaler, device,
                                      args.grad_clip)
        val_stats = evaluate(model, val_loader, criterion, device,
                             num_classes, model.stride)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        seconds = time.time() - started

        record = {
            "epoch": epoch, "lr": lr, "seconds": round(seconds, 2),
            "train_loss": train_stats["loss"],
            "train_obj": train_stats["obj"],
            "train_box": train_stats["box"],
            "train_cls": train_stats["cls"],
            "grad_norm": train_stats["grad_norm"],
            "val_loss": val_stats["loss"], "val_obj": val_stats["obj"],
            "val_box": val_stats["box"], "val_cls": val_stats["cls"],
            "val_map50": val_stats["map50"],
        }
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()
        for key, value in record.items():
            if key != "epoch":
                writer.add_scalar(key, value, epoch)
        log_augmented_samples(writer, train_set, epoch, class_names)
        if epoch % args.log_images_every == 0 or epoch == 1:
            writer.add_image(
                "val/predictions",
                render_predictions(model, val_set, device, model.stride,
                                   class_names), epoch, dataformats="HWC")

        should_stop = stopper.step(val_stats["map50"], epoch)
        if stopper.improved:
            save_checkpoint(best_path, model, epoch, record, class_names,
                            args)
        LOGGER.info(
            "Epoch %3d/%d | train %.4f | val %.4f | mAP50 %.4f | "
            "lr %.2e | %s%.1fs", epoch, args.epochs, train_stats["loss"],
            val_stats["loss"], val_stats["map50"], lr,
            "* " if stopper.improved else "", seconds)
        if should_stop:
            LOGGER.info("Early stopping at epoch %d (best mAP50 %.4f)",
                        epoch, stopper.best)
            break
    metrics_file.close()

    # Final report with the best checkpoint.
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    final = evaluate(model, val_loader, criterion, device, num_classes,
                     model.stride)
    per_class = {
        name: (None if math.isnan(ap) else round(ap, 4))
        for name, ap in zip(class_names, final["ap_per_class"])
    }
    summary = {
        "best_epoch": checkpoint["epoch"], "val_loss": final["loss"],
        "val_map50": final["map50"], "ap50_per_class": per_class,
        "train_images": len(train_set), "val_images": len(val_set),
        "parameters": n_params,
    }
    (args.metrics_dir / "final_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Final (best epoch %d): mAP50 %.4f | per-class AP50 %s",
                checkpoint["epoch"], final["map50"], per_class)

    import cv2  # local import: only needed for saving the preview image
    preview = render_predictions(model, val_set, device, model.stride,
                                 class_names)
    cv2.imwrite(str(args.metrics_dir / "val_predictions.jpg"),
                cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    writer.close()
    LOGGER.info("Saved checkpoint, metrics and preview. Training done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
