"""Build coordinate labels from LP annotations + frozen BlazeFace pseudo labels.

Default: the previously reviewed 25 images. --all explicitly scans unreviewed LP.
No marked image is used as input. A failure to detect the target is recorded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.io import loadmat
import torch

from geometry import read_rgb, preprocess, detections, iou
from model import load_model
from schema import GT_NUMBERS, SCHEMA


def source_group(path):
    stem = re.sub(r"\s+", "", Path(path).stem)
    for pattern in (r"(AFW_\d+)_", r"(HELEN_\d+)_", r"(IBUG_image_\d+)_",
                    r"(LFPW_image_(?:train|test)_\d+)_"):
        match = re.match(pattern, stem)
        if match:
            return match.group(1)
    raise ValueError(f"Unknown source grouping: {path}")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=here / "checkpoints/pretrained/original6.pt")
    p.add_argument("--selection", type=Path, default=here.parent / "data/blazeface_300w_lp_25_selection.json")
    p.add_argument("--all", action="store_true", help="Use all non-flipped LP images, including unreviewed faces")
    p.add_argument("--data-root", type=Path, default=root / "DATA/300W_LP")
    p.add_argument("--output", type=Path, default=here / "data/reviewed25.json")
    p.add_argument("--threshold", type=float, default=.7)
    p.add_argument("--minimum-iou", type=float, default=.3)
    p.add_argument("--validation-fraction", type=float, default=.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    p.add_argument("--visibility-masks", type=Path, help="JSON mapping absolute image paths to visible output IDs (1..29)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a new manifest name")
    if not 0 < args.validation_fraction < 1 or not 0 < args.threshold < 1 or not 0 < args.minimum_iou <= 1:
        p.error("Invalid fraction, threshold or minimum IoU")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu")
    teacher, checkpoint = load_model(args.teacher, args.device)
    teacher.eval()
    if teacher.num_points != 6:
        p.error("Teacher must be the converted original six-point model")
    if args.all:
        candidates = []
        for subset in ("AFW", "HELEN", "IBUG", "LFPW"):
            for image in sorted((args.data_root / subset).glob("*.jpg")):
                candidates.append({"source": str(image.resolve()),
                                   "annotation": str((args.data_root / "landmarks" / subset /
                                                      (image.stem + "_pts.mat")).resolve())})
    else:
        candidates = json.loads(args.selection.read_text())["samples"]
    if not candidates:
        p.error("No images found")
    if args.limit:
        candidates = candidates[:args.limit]
    masks = json.loads(args.visibility_masks.read_text()) if args.visibility_masks else None
    rows, rejected = [], []
    for index, row in enumerate(candidates):
        image = str(Path(row["source"]).resolve())
        annotation = str(Path(row["annotation"]).resolve())
        if masks is not None and image not in masks:
            rejected.append({"image": image, "reason": "no_reviewed_visibility_mask"})
            continue
        visible = masks[image] if masks is not None else list(range(1, 30))
        if (not isinstance(visible, list) or len(set(visible)) != len(visible) or
                any(type(n) is not int or not 1 <= n <= 29 for n in visible)):
            raise ValueError(f"Invalid visible output IDs for {image}")
        if not any(n <= 26 for n in visible):
            rejected.append({"image": image, "reason": "no_visible_GT_points"})
            continue
        rgb = read_rgb(image)
        tensor, side, offset = preprocess(rgb)
        pts = np.asarray(loadmat(annotation)["pts_3d"], dtype=np.float32) - 1
        if pts.shape != (68, 2) or not np.isfinite(pts).all():
            raise ValueError(f"Expected finite 68x2 projected pts_3d: {annotation}")
        box = np.concatenate((pts.min(0), pts.max(0)))
        target_box = (box + np.tile(offset, 2)) / side
        with torch.inference_mode():
            reg, logits = teacher(tensor[None].to(args.device))
        found = detections(reg[0], logits[0], args.threshold)
        chosen = max(found, key=lambda d: float(iou(target_box, d["box"]))) if found else None
        if chosen is None or float(iou(target_box, chosen["box"])) < args.minimum_iou:
            rejected.append({"image": image, "reason": "teacher_target_not_detected_or_low_iou"})
            continue
        pseudo = np.asarray(chosen["points"], dtype=np.float32)[[0, 1, 3]] * side - offset
        labels = np.concatenate((pts[np.array(GT_NUMBERS) - 1], pseudo))
        group = source_group(image)
        value = int(hashlib.sha256(f"{args.seed}:{group}".encode()).hexdigest()[:16], 16) / 2**64
        rows.append({"image": image, "annotation": annotation, "image_sha256": file_hash(image),
                     "annotation_sha256": file_hash(annotation), "source_group": group,
                     "split": "val" if value < args.validation_fraction else "train",
                     "points_xy": labels.tolist(), "supervised": [n in visible for n in range(1, 30)],
                     "gt_bbox_xyxy": box.tolist(), "teacher_score": chosen["score"],
                     "teacher_candidates": chosen["candidates"], "teacher_weights": chosen["weights"],
                     "teacher_target_iou": float(iou(target_box, chosen["box"])),
                     "visibility_source": str(args.visibility_masks) if masks is not None else "unknown; all annotated coordinates",
                     "image_review": row.get("selection_note", "unreviewed; glasses/beard may be present")})
        if (index + 1) % 100 == 0:
            print(f"Prepared {index + 1}/{len(candidates)}; usable {len(rows)}", flush=True)
    manifest = {"schema": SCHEMA, "teacher": str(args.teacher.resolve()),
                "teacher_sha256": file_hash(args.teacher), "teacher_provenance": checkpoint["provenance"],
                "preprocess": "full stored RGB; square letterbox 128; range [-1,1]",
                "threshold": args.threshold, "minimum_iou": args.minimum_iou,
                "validation_fraction": args.validation_fraction, "split_seed": args.seed,
                "visibility_masked": masks is not None, "candidate_count": len(candidates),
                "samples": rows, "rejected": rejected,
                "counts": {s: sum(r["split"] == s for r in rows) for s in ("train", "val")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"{args.output}: {manifest['counts']}; rejected {len(rejected)}")
    print("GT26 are dataset coordinates; the final 3 are teacher pseudo labels, not verified GT.")
    if masks is None:
        print("Visibility is UNKNOWN: hidden-side annotations are included. No glasses/beard filtering inferred.")


if __name__ == "__main__":
    main()

