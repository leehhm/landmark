"""Export the proposed correspondence and review images from the local viewer."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wflw_mapping import mapping_rows, map_wflw26, map_wflw29


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--viewer", type=Path, default=root / "FreqFLD/landmark_68_viewer.html")
    p.add_argument("--output", type=Path, default=root / "RESULT/MediaPipe/blazeface29/wflw_mapping")
    p.add_argument("--include-centers", action="store_true", help="Add native pupils97/98 and derived mouth midpoint91/95")
    a = p.parse_args()
    if a.output.exists():
        p.error("Output exists; use another --output")
    text = a.viewer.read_text()
    match = re.search(r'<script id="sampleData" type="application/json">(.*?)</script>', text, re.S)
    samples = json.loads(match.group(1))["samples"]
    samples = [r for r in samples if r["dataset"] == "WFLW"]
    if len(samples) != 5:
        raise ValueError("Expected the existing five WFLW directional examples")
    # Confirm cached viewer coordinates are the actual dataset annotation.
    native = {}
    for split in ("train", "test"):
        path = root / f"DATA/WFLW/WFLW_annotations/list_98pt_rect_attr_train_test/list_98pt_rect_attr_{split}.txt"
        for line in path.read_text().splitlines():
            fields = line.split()
            source = str(root / "DATA/WFLW/WFLW_images" / fields[-1])
            if any(r["source"] == source for r in samples):
                native.setdefault(source, []).append(np.array(fields[:196], np.float32).reshape(98, 2))
    for row in samples:
        points = np.array(row["original_points"], np.float32)
        if not any(np.allclose(points, pts, atol=.002, rtol=0) for pts in native.get(row["source"], [])):
            raise ValueError(f"Viewer points do not match native WFLW annotations: {row['source']}")
    a.output.mkdir(parents=True)
    rows = mapping_rows(a.include_centers)
    with (a.output / "mapping.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    colors = {"eyebrow": "orange", "jaw": "cyan", "eye_corner": "lime",
              "nose_bridge": "violet", "nose_base": "pink", "outer_lip": "yellow",
              "right_pupil": "#ff6666", "left_pupil": "#ff6666", "mouth_center": "#ff6666"}
    for sample in samples:
        pts = np.array(sample["original_points"], np.float32)
        mapped, _ = (map_wflw29 if a.include_centers else map_wflw26)(pts)
        with Image.open(sample["source"]) as im:
            crop = im.convert("RGB").crop(sample["crop_box"])
        scale = 700 / max(crop.size)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)))
        panels = []
        for mode in ("native", "mapped"):
            canvas = Image.new("RGB", (740, 800), (24, 28, 35)); canvas.paste(crop, (20, 70))
            pen = ImageDraw.Draw(canvas)
            pen.text((15, 12), f"{sample['direction']} | " + ("WFLW 1-98" if mode == "native" else
                     "Mapped 29 (L=LP68, W=WFLW, M=midpoint)" if a.include_centers else
                     "Mapped LP26 (L = LP68 ID)"), font=title_font, fill="white")
            def xy(point):
                return ((point[0] - sample["crop_box"][0]) * scale + 20,
                        (point[1] - sample["crop_box"][1]) * scale + 70)
            entries = [(point, str(i+1), "#dddddd", False) for i, point in enumerate(pts)] if mode == "native" else [
                (point, f"L{r['lp68_id_1based']}" if r['lp68_id_1based'] is not None else
                 f"W{r['wflw_direct_id_1based']}" if r['wflw_direct_id_1based'] is not None else "M(91,95)",
                 colors[r["region"]], len(r["weights"]) == 2)
                for point, r in zip(mapped, rows)]
            for point, label, color, derived in entries:
                x, y = xy(point)
                if derived:
                    pen.rectangle((x-4, y-4, x+4, y+4), outline=color, width=2)
                else:
                    pen.ellipse((x-3, y-3, x+3, y+3), fill=color)
                pen.text((x+5, y-13), label, font=font, fill=color, stroke_width=1, stroke_fill="black")
            pen.text((15, 775), "Square = derived midpoint | Includes annotated hidden points", font=font, fill="white")
            panels.append(canvas)
        combined = Image.new("RGB", (1480, 800)); combined.paste(panels[0]); combined.paste(panels[1], (740, 0))
        combined.save(a.output / (sample["direction"] + ".jpg"), quality=95)
        (a.output / (sample["direction"] + ".json")).write_text(json.dumps({
            "source": sample["source"], "original_wflw98": pts.tolist(), "mapped_lp26": mapped[:26].tolist(),
            **({"mapped29": mapped.tolist(), "center_policy": "dataset_native_centers_v1"} if a.include_centers else {}),
            "mapping": rows, "visibility": "unknown; visualization includes all annotated points",
            "review": sample.get("review"), "native_annotation_verified": True}, indent=2, ensure_ascii=False))
    (a.output / "mapping.json").write_text(json.dumps({"mapping": rows, "index_base": 1,
        "status": "proposal; not connected to training", "extra3":
        "WFLW97,98 and midpoint91/95; no teacher used; not identical to teacher centers" if a.include_centers else
        "Keep existing BlazeFace teacher D0,D1,D3; WFLW pupil labels are a different definition",
        "sources": ["https://github.com/wywu/LAB", "local WFLW annotations", str(a.viewer)]}, indent=2))
    print(f"Saved mapping table and five directional comparisons: {a.output}")


if __name__ == "__main__":
    main()
