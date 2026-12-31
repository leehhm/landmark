import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from geometry import preprocess, read_rgb
from schema import SCHEMA, MIXED_SCHEMA


class LandmarkDataset(Dataset):
    def __init__(self, manifest_path, split):
        self.manifest = json.loads(Path(manifest_path).read_text())
        if self.manifest["schema"] not in (SCHEMA, MIXED_SCHEMA):
            raise ValueError("Manifest schema does not match this 29-point model")
        self.rows = [r for r in self.manifest["samples"] if r["split"] == split]
        groups = {s: {r["source_group"] for r in self.manifest["samples"] if r["split"] == s}
                  for s in ("train", "val", "test")}
        if any(groups[a] & groups[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise ValueError("Train/validation/test source overlap")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        tensor, side, offset = preprocess(read_rgb(row["image"]))
        points = (np.array(row["points_xy"], np.float32) + offset) / side
        weights = torch.zeros(896)
        weights[row["teacher_candidates"]] = torch.tensor(row["teacher_weights"])
        box = np.array(row["gt_bbox_xyxy"], np.float32)
        normalizer = float(np.sqrt(np.prod(box[2:] - box[:2])))
        if normalizer <= 0 or not torch.isclose(weights.sum(), torch.tensor(1.), atol=1e-5):
            raise ValueError(f"Invalid annotation or candidate weights: {row['image']}")
        return {"image": tensor, "points": torch.from_numpy(points),
                "mask": torch.tensor(row["supervised"], dtype=torch.bool),
                "pseudo_mask": torch.tensor(row.get("pseudo_mask", [False]*26+[True]*3), dtype=torch.bool),
                "dataset": row.get("dataset", "300W-LP"),
                "weights": weights, "side": float(side), "normalizer": normalizer}

