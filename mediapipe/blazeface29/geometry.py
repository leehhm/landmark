"""Letterbox, raw BlazeFace decoding and weighted NMS, shared by all scripts."""
import cv2
import numpy as np
from PIL import Image
import torch


def read_rgb(path):
    with Image.open(path) as im:
        # LP annotations are defined on stored pixels, not EXIF-rotated pixels.
        if im.getexif().get(274, 1) != 1:
            raise ValueError(f"Rotate image AND annotations explicitly before use: {path}")
        return np.array(im.convert("RGB"))


def preprocess(rgb):
    h, w = rgb.shape[:2]
    side = max(w, h)
    offset = np.array([(side - w) / 2, (side - h) / 2], dtype=np.float32)
    matrix = np.array([[128 / side, 0, offset[0] * 128 / side],
                       [0, 128 / side, offset[1] * 128 / side]], dtype=np.float32)
    pixels = cv2.warpAffine(rgb, matrix, (128, 128), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    tensor = torch.from_numpy(pixels.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1)
    return tensor, side, offset


def anchors(device=None):
    return torch.tensor([[(x + .5) / grid, (y + .5) / grid]
                         for grid, repeats in [(16, 2), (8, 6)]
                         for y in range(grid) for x in range(grid) for _ in range(repeats)],
                        dtype=torch.float32, device=device)


def decode(regressors):
    a = anchors(regressors.device)
    centers = regressors[..., :2] / 128 + a
    sizes = regressors[..., 2:4] / 128
    boxes = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)
    points = regressors[..., 4:].reshape(*regressors.shape[:-1], -1, 2) / 128 + a[:, None, :]
    return boxes, points


def iou(box, boxes):
    box, boxes = np.asarray(box), np.asarray(boxes)
    wh = np.maximum(0, np.minimum(box[2:], boxes[..., 2:]) - np.maximum(box[:2], boxes[..., :2]))
    intersection = wh[..., 0] * wh[..., 1]
    area1 = np.prod(np.maximum(0, box[2:] - box[:2]))
    area2 = np.prod(np.maximum(0, boxes[..., 2:] - boxes[..., :2]), axis=-1)
    return intersection / np.maximum(area1 + area2 - intersection, 1e-9)


def detections(regressors, logits, threshold=.7, nms_iou=.5):
    """One image. Retain candidate IDs/weights to supervise the same candidates."""
    boxes, points = decode(regressors.detach())
    boxes, points = boxes.cpu().numpy(), points.cpu().numpy()
    scores = torch.sigmoid(logits.detach().flatten()).cpu().numpy()
    remaining = np.flatnonzero((scores >= threshold) & (boxes[:, 2] > boxes[:, 0]) &
                              (boxes[:, 3] > boxes[:, 1]))
    remaining = remaining[np.argsort(-scores[remaining], kind="stable")]
    output = []
    while len(remaining):
        group_mask = iou(boxes[remaining[0]], boxes[remaining]) >= nms_iou
        group = remaining[group_mask]
        weights = scores[group] / scores[group].sum()
        output.append(dict(score=float(scores[remaining[0]]),
                           box=(boxes[group] * weights[:, None]).sum(0).tolist(),
                           points=(points[group] * weights[:, None, None]).sum(0).tolist(),
                           candidates=group.tolist(), weights=weights.tolist()))
        remaining = remaining[~group_mask]
    return output

