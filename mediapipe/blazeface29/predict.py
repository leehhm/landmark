"""Run the single 29-point model on unmarked images; no teacher is needed."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from geometry import preprocess, detections
from model import load_model
from schema import SCHEMA, MIXED_SCHEMA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    bundled = Path(__file__).resolve().parents[2] / "models/blazeface29.pt"
    p.add_argument("--checkpoint", type=Path, default=bundled)
    p.add_argument("--images", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=.7)
    p.add_argument("--numbers", action="store_true", help="Draw output IDs 1..29 (not LP68 IDs)")
    p.add_argument("--allow-initialized", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a different folder")
    if not 0 < args.threshold < 1:
        p.error("threshold must be between zero and one")
    if len({path.stem for path in args.images}) != len(args.images):
        p.error("Input names would collide in the output folder")
    torch.set_num_threads(2)
    model, checkpoint = load_model(args.checkpoint, args.device)
    if args.checkpoint.resolve() == bundled:
        checkpoint.setdefault("schema", MIXED_SCHEMA)
        checkpoint.setdefault("trained_steps", None)
    if model.num_points != 29 or checkpoint["schema"] not in (SCHEMA, MIXED_SCHEMA):
        p.error("Expected a matching 29-point model")
    if checkpoint["trained_steps"] == 0 and not args.allow_initialized:
        p.error("Checkpoint has no 29-point training. Use a trained model or --allow-initialized for inspection only")
    model.eval()
    args.output.mkdir(parents=True)
    for path in args.images:
        # Inference photos have no GT coordinates to rotate alongside the pixels.
        # Keep the strict annotation-aware loader used for training unchanged.
        with Image.open(path) as source:
            source_orientation = source.getexif().get(274, 1)
            rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"))
        tensor, side, offset = preprocess(rgb)
        with torch.inference_mode():
            reg, scores = model(tensor[None].to(args.device))
        found = detections(reg[0], scores[0], args.threshold)
        image = Image.fromarray(rgb)
        pen = ImageDraw.Draw(image)
        records = []
        radius = max(2, round(max(image.size) / 300))
        for face in found:
            box = np.array(face["box"]) * side - np.tile(offset, 2)
            points = np.array(face["points"]) * side - offset
            pen.rectangle(tuple(box), outline=(40, 140, 255), width=2)
            for index, (x, y) in enumerate(points):
                color = (40, 240, 100) if index < 26 else (255, 145, 40)
                pen.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
                if args.numbers:
                    pen.text((x+radius+1, y), str(index+1), fill=color, stroke_width=1, stroke_fill="black")
            records.append({"detection_score": face["score"], "bbox_xyxy": box.tolist(),
                            "points_xy": points.tolist(), "point_count": 29})
        image.save(args.output / (path.stem + "_29.jpg"), quality=95)
        metadata = {"image": str(path.resolve()), "checkpoint": str(args.checkpoint.resolve()),
                    "trained_steps": checkpoint["trained_steps"], "schema": checkpoint["schema"],
                    "threshold": args.threshold, "detections": records,
                    "visibility_filtered": False, "units": "EXIF-oriented image pixels",
                    "source_exif_orientation": source_orientation,
                    "image_size_wh": list(image.size),
                    "colors": {"green": "dataset26-supervised predictions", "orange": "center3 predictions; target source depends on training dataset"}}
        (args.output / (path.stem + "_29.json")).write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        print(f"{path.name}: {len(records)} detected faces, 29 output points per face")
    print(f"Saved {args.output}; training steps={checkpoint['trained_steps']}")


if __name__ == "__main__":
    main()

