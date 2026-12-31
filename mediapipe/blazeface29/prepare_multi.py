"""Four-dataset catalog, explicit face review, and shared 29-point preparation.

Raw images are never changed. --review-policy all bypasses appearance filtering
without changing manual review decisions or claiming unreviewed faces are clean.
Official 300W/WFLW test images and related LP source groups remain test-only.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import loadmat
import torch

from geometry import read_rgb, preprocess, detections, iou
from model import load_model
from prepare import source_group, file_hash
from schema import GT_NUMBERS, MIXED_SCHEMA
from wflw_mapping import map_wflw29

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "DATA"
REVIEW_FIELDS = ["id", "dataset", "image", "annotation", "decision", "image_sha256", "reason"]


def group_for(dataset, image, official_split):
    stem = re.sub(r"\s+", "", Path(image).stem)
    if dataset == "300W-LP":
        group = source_group(image)
        if group.startswith(("AFW_", "HELEN_")):
            return "300W:photo:" + group.split("_")[1]
        if group.startswith("IBUG_"):
            return "300W:ibug:" + str(int(group.rsplit("_", 1)[1]))
        match = re.fullmatch(r"LFPW_image_(train|test)_(\d+)", group)
        return f"300W:lfpw:{match[1]}:{int(match[2])}"
    if dataset == "300W":
        if Path(image).parent.name == "ibug":
            return "300W:ibug:" + str(int(stem.split("_")[1]))
        if stem.startswith("image_"):
            return f"300W:lfpw:{'train' if official_split == 'train' else 'test'}:{int(stem.split('_')[1])}"
        return "300W:photo:" + stem.split("_")[0]
    return dataset + ":" + str(image)


def all_records(data_root):
    rows = []
    def add(dataset, image, annotation, split, **extra):
        image, annotation = str(image.resolve()), str(annotation.resolve())
        if not Path(image).is_file() or not Path(annotation).is_file():
            raise FileNotFoundError(image + " or " + annotation)
        identity = [dataset, image, annotation, extra.get("line", 0)]
        rows.append({"id": hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24],
                     "dataset": dataset, "image": image, "annotation": annotation,
                     "official_split": split, "source_group": group_for(dataset, image, split), **extra})
    for filename, split in [("train.tsv", "train"), ("test.tsv", "test"), ("test_ibug.tsv", "test")]:
        for values in csv.reader((data_root / "300W" / filename).open(), delimiter="\t"):
            if values:
                path = data_root / "300W" / values[0]
                add("300W", path, path.with_suffix(".pts"), split)
    for subset in ("AFW", "HELEN", "IBUG", "LFPW"):
        for path in sorted((data_root / "300W_LP" / subset).glob("*.jpg")):
            add("300W-LP", path, data_root / "300W_LP/landmarks" / subset / (path.stem + "_pts.mat"), "development")
    for path in sorted((data_root / "AFLW/AFLW2000").glob("*.jpg")):
        add("AFLW2000", path, path.with_suffix(".mat"), "development")
    for split in ("train", "test"):
        annotation = data_root / f"WFLW/WFLW_annotations/list_98pt_rect_attr_train_test/list_98pt_rect_attr_{split}.txt"
        for line, text in enumerate(annotation.read_text().splitlines(), 1):
            fields = text.split()
            if len(fields) != 207:
                raise ValueError(f"Invalid WFLW annotation {annotation}:{line}")
            add("WFLW", data_root / "WFLW/WFLW_images" / fields[-1], annotation, split,
                line=line, native_points=np.array(fields[:196], np.float32).reshape(98, 2).tolist(),
                native_occlusion=int(fields[204]))
    if set(r["dataset"] for r in rows) != {"300W", "300W-LP", "AFLW2000", "WFLW"}:
        raise ValueError("One or more datasets are missing")
    test_groups = {r["source_group"] for r in rows if r["official_split"] == "test"}
    for row in rows:
        row["reserved_test"] = row["source_group"] in test_groups
    return rows


def points_for(row):
    if row["dataset"] == "WFLW":
        points = np.asarray(row["native_points"], np.float32)
    elif row["dataset"] == "300W":
        body = Path(row["annotation"]).read_text().split("{", 1)[1].split("}", 1)[0]
        points = np.array([line.split() for line in body.splitlines() if line.strip()], np.float32)
    elif row["dataset"] == "300W-LP":
        points = np.asarray(loadmat(row["annotation"], variable_names=["pts_3d"])["pts_3d"], np.float32) - 1
    else:
        points = np.asarray(loadmat(row["annotation"], variable_names=["pt3d_68"])["pt3d_68"][:2].T, np.float32) - 1
    expected = 98 if row["dataset"] == "WFLW" else 68
    if points.shape != (expected, 2) or not np.isfinite(points).all():
        raise ValueError(f"Invalid points: {row['id']}")
    return points


def catalog(args):
    if args.catalog.exists() or args.reviews.exists():
        raise ValueError("Catalog/reviews already exist; preserve your decisions and use different paths")
    rows = all_records(args.data_root)
    decisions = {r["id"]: {key: r.get(key, "") for key in REVIEW_FIELDS} for r in rows}
    for d in decisions.values():
        d.update(decision="pending", reason="Not reviewed for glasses/beard/external obstruction")
    # Reuse exact-image, hash-verified prior approvals. Never propagate by person
    # or source family: synthetic poses can expose different external occlusion.
    prior_path = HERE.parent / "data/blazeface_300w_lp_25_selection.json"
    prior = {r["source"]: r for r in json.loads(prior_path.read_text())["samples"]} if prior_path.is_file() else {}
    for row in rows:
        old = prior.get(row["image"]) if row["dataset"] == "300W-LP" else None
        if old and file_hash(row["image"]) == old["source_sha256"]:
            decisions[row["id"]].update(decision="approved", image_sha256=old["source_sha256"],
                                         reason=old["selection_note"])
    args.catalog.parent.mkdir(parents=True, exist_ok=True)
    args.reviews.parent.mkdir(parents=True, exist_ok=True)
    args.catalog.write_text(json.dumps({"samples": rows, "datasets": dict(Counter(r["dataset"] for r in rows)),
        "policy": "all angles; approved-only; no glasses/beard/external obstruction; official test families held out; AFLW2000 used for development"}))
    with args.reviews.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS); w.writeheader(); w.writerows(decisions.values())
    print(dict(Counter(r["dataset"] for r in rows)), flush=True)
    print(f"Review table: {args.reviews}; pending={sum(d['decision']=='pending' for d in decisions.values())}")


def review_sheet(args):
    """Generate a contact sheet to inspect in VS Code; edit the matching CSV rows."""
    catalog_rows = {r["id"]: r for r in json.loads(args.catalog.read_text())["samples"]}
    reviews = list(csv.DictReader(args.reviews.open()))
    selected = [r for r in reviews if r["decision"] == "pending" and
                (not args.dataset or r["dataset"] == args.dataset)][args.offset:args.offset+args.count]
    if not selected:
        raise ValueError("No pending rows in this page")
    if args.output.exists():
        raise ValueError("Output already exists")
    sheet = Image.new("RGB", (280*5, 330*((len(selected)+4)//5)), (25, 25, 25))
    for i, review in enumerate(selected):
        row = catalog_rows[review["id"]]; points = points_for(row)
        low, high = points.min(0), points.max(0); center = (low+high)/2
        side = float((high-low).max())*1.35
        with Image.open(row["image"]) as im:
            crop = im.convert("RGB").crop((*tuple(center-side/2), *tuple(center+side/2))).resize((270, 270))
        x, y = i%5*280, i//5*330
        sheet.paste(crop, (x, y+50)); pen = ImageDraw.Draw(sheet)
        pen.text((x+3, y+3), f"{i+args.offset} {row['dataset']}\n{row['id']}", fill="white")
        review["image_sha256"] = file_hash(row["image"])
    # Only add fingerprints to rows displayed for review, retaining all decisions.
    with args.reviews.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS); w.writeheader(); w.writerows(reviews)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"{args.output}: review these IDs, then set decision=approved/rejected in {args.reviews}")


def build(args):
    if args.output.exists():
        raise ValueError("Output already exists; use another manifest name")
    all_rows = json.loads(args.catalog.read_text())["samples"]
    decisions = list(csv.DictReader(args.reviews.open()))
    if len({d['id'] for d in decisions}) != len(decisions):
        raise ValueError("Duplicate review IDs")
    reviews = {d["id"]: d for d in decisions}
    if set(reviews) != {r['id'] for r in all_rows}:
        raise ValueError("Review CSV and catalog do not describe the same candidates")
    if any(d["decision"] not in ("approved", "rejected", "pending") for d in decisions):
        raise ValueError("Use approved, rejected or pending in the decision column")
    pending = sum(d["decision"] == "pending" for d in decisions)
    use_all = args.review_policy == "all"
    if pending and not args.allow_partial_review and not use_all:
        raise ValueError(f"{pending} pending reviews. Complete review or explicitly use --allow-partial-review for a smaller experiment")
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    model, checkpoint = load_model(args.teacher, args.device); model.eval()
    if model.num_points != 6:
        raise ValueError("Use original6.pt as the candidate detector")
    selected = all_rows if use_all else [r for r in all_rows if reviews[r["id"]]["decision"] == "approved"]
    print(f"Review policy={args.review_policy}; selected={len(selected)}/{len(all_rows)}; "
          f"unreviewed={pending}. Appearance filtering={'OFF' if use_all else 'ON'}", flush=True)
    parent = {r["source_group"]: r["source_group"] for r in selected}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]; g = parent[g]
        return g
    seen_pixels = {}; test_groups = set(); prepared = []; rejected = []
    for i, row in enumerate(selected):
        review = reviews[row["id"]]
        image_hash = file_hash(row["image"])
        if not use_all and (not review["image_sha256"] or image_hash != review["image_sha256"]):
            raise ValueError(f"Missing/stale image fingerprint for approval {row['id']}; generate review-sheet first")
        rgb = read_rgb(row["image"]); pts = points_for(row)
        digest = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        group = row["source_group"]
        if digest in seen_pixels:
            parent[find(group)] = find(seen_pixels[digest])
        else:
            seen_pixels[digest] = group
        if row["reserved_test"]:
            test_groups.add(group)
        x, side, offset = preprocess(rgb)
        bbox = np.concatenate((pts.min(0), pts.max(0)))
        normalized = (bbox+np.tile(offset, 2))/side
        with torch.inference_mode():
            reg, cls = model(x[None].to(args.device))
        found = detections(reg[0], cls[0], args.threshold)
        chosen = max(found, key=lambda d: float(iou(normalized, d["box"]))) if found else None
        if chosen is None or float(iou(normalized, chosen["box"])) < .3:
            rejected.append({"id": row["id"], "dataset": row["dataset"], "reason": "target_not_detected"}); continue
        if row["dataset"] == "WFLW":
            points, _ = map_wflw29(pts)
            pseudo = [False]*29
            target_kinds = ["native_or_derived"]*26 + ["native", "native", "derived"]
        else:
            centers = np.asarray(chosen["points"], np.float32)[[0, 1, 3]]*side-offset
            points = np.concatenate((pts[np.array(GT_NUMBERS)-1], centers))
            pseudo = [False]*26+[True]*3
            target_kinds = ["native"]*26+["teacher"]*3
        prepared.append({"id": row["id"], "dataset": row["dataset"], "image": row["image"],
            "annotation": row["annotation"], "image_sha256": image_hash,
            "source_group": group, "points_xy": points.tolist(), "supervised": [True]*29,
            "pseudo_mask": pseudo, "target_kinds": target_kinds, "gt_bbox_xyxy": bbox.tolist(),
            "teacher_candidates": chosen["candidates"], "teacher_weights": chosen["weights"],
            "teacher_score": chosen["score"],
            "image_review": "not required; appearance filtering disabled" if use_all else review["reason"],
            "review_decision": review["decision"],
            "official_split": row["official_split"], "visibility_source": "unknown; all annotated coordinates"})
        if (i+1)%100 == 0:
            print(f"Prepared {i+1}/{len(selected)}", flush=True)
    test_roots = {find(g) for g in test_groups}
    for row in prepared:
        group = row["source_group"] = find(row["source_group"])
        value = int(hashlib.sha256(f"{args.seed}:{group}".encode()).hexdigest()[:16],16)/2**64
        row["split"] = "test" if group in test_roots else "val" if value < args.val_fraction else "train"
    counts = Counter(r["dataset"]+"/"+r["split"] for r in prepared)
    manifest = {"schema": MIXED_SCHEMA, "samples": prepared, "rejected": rejected,
        "teacher_provenance": checkpoint["provenance"], "teacher_sha256": file_hash(args.teacher),
        "visibility_masked": False, "candidate_count": len(all_rows),
        "selected_before_detection": len(selected),
        "approved_before_detection": sum(d["decision"] == "approved" for d in decisions),
        "review_policy": args.review_policy, "appearance_filtering": not use_all,
        "pending_review": pending, "partial_review": bool(pending) and not use_all, "counts_by_dataset": dict(counts),
        "counts": dict(Counter(r["split"] for r in prepared)), "split_seed": args.seed,
        "validation_fraction": args.val_fraction, "threshold": args.threshold,
        "limitations": ["Same-person distinct photos are not fully identified.",
            "Original test families held out; AFLW2000 is a development dataset in this experiment.",
            "WFLW native pupil/lip targets and teacher centers differ in definition.",
            "Backbone pretraining exposure is unknown; this is not an untouched benchmark.",
            "Self-occluded annotated points remain supervised; image-level review is separate."]}
    if not prepared:
        raise ValueError("No selected and detectable samples")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({"counts": counts, "pending_review": pending, "detection_failures": len(rejected)}, indent=2))
    print(f"Saved {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("catalog", "review-sheet", "build"))
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--catalog", type=Path, default=HERE/"data/mixed_catalog.json")
    p.add_argument("--reviews", type=Path, default=HERE/"data/mixed_reviews.csv")
    p.add_argument("--output", type=Path)
    p.add_argument("--teacher", type=Path, default=HERE/"checkpoints/pretrained/original6.pt")
    p.add_argument("--allow-partial-review", action="store_true")
    p.add_argument("--review-policy", choices=("reviewed", "all"), default="reviewed",
                   help="all includes approved, pending and rejected faces without eyewear/beard filtering")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threshold", type=float, default=.7)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=.2)
    p.add_argument("--dataset", choices=("300W", "300W-LP", "AFLW2000", "WFLW"))
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, default=25)
    a = p.parse_args()
    if not 0 < a.threshold < 1 or not 0 < a.val_fraction < 1 or a.threads < 1:
        p.error("Invalid numeric argument")
    if a.offset < 0 or not 1 <= a.count <= 100:
        p.error("Invalid review page")
    if a.mode == "review-sheet" and not a.output:
        p.error("review-sheet requires --output image.jpg")
    if a.mode == "build" and not a.output:
        a.output = HERE/"data/mixed29.json"
    {"catalog": catalog, "review-sheet": review_sheet, "build": build}[a.mode](a)


if __name__ == "__main__":
    main()
