"""Train expanded point heads on fixed pretrained BlazeFace detections.

The backbone, box heads and classification heads remain frozen. Thus offline
teacher candidate IDs and NMS weights stay valid throughout training/evaluation.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import LandmarkDataset
from geometry import decode
from model import load_model
from schema import SCHEMA, MIXED_SCHEMA
from sampling import BalancedDatasetBatchSampler


def point_loss(predictions, target, masks, candidate_weights, pseudo_weight, pseudo_mask=None):
    # Mask BEFORE arithmetic so an unknown target can never generate a NaN loss.
    active = masks & torch.isfinite(target).all(-1)
    safe_target = torch.where(active[..., None], target, torch.zeros_like(target))
    point_weights = active.to(predictions.dtype)
    if pseudo_mask is None:
        pseudo_mask = torch.zeros_like(active)
        pseudo_mask[:, 26:] = True
    point_weights *= torch.where(pseudo_mask, pseudo_weight, 1.)
    if (point_weights.sum(1) <= 0).any():
        raise ValueError("Each sample needs at least one supervised point")
    errors = F.smooth_l1_loss(predictions * 128, safe_target[:, None].expand_as(predictions) * 128,
                              reduction="none", beta=1.).mean(-1)
    per_candidate = (errors * point_weights[:, None]).sum(-1) / point_weights.sum(-1)[:, None]
    return (per_candidate * candidate_weights).sum(-1).mean()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = {"gt26_pixel_error": [], "gt26_bbox_nme_percent": [], "pseudo3_agreement_px": [],
              "dataset_center3_error_px": []}
    per_dataset = defaultdict(lambda: defaultdict(list))
    for batch in loader:
        reg, _ = model(batch["image"].to(device, non_blocking=True))
        _, points = decode(reg)
        # Exactly the same weighted NMS cluster as inference: frozen box/score.
        prediction = (points * batch["weights"].to(device)[:, :, None, None]).sum(1).cpu()
        errors = torch.linalg.vector_norm(prediction - batch["points"], dim=-1)
        errors = errors * batch["side"][:, None]
        for i in range(len(errors)):
            mask = batch["mask"][i]
            if mask[:26].any():
                gt = float(errors[i, :26][mask[:26]].mean())
                totals["gt26_pixel_error"].append(gt)
                totals["gt26_bbox_nme_percent"].append(gt / float(batch["normalizer"][i]) * 100)
                per_dataset[batch["dataset"][i]]["gt26_pixel_error"].append(gt)
                per_dataset[batch["dataset"][i]]["gt26_bbox_nme_percent"].append(gt / float(batch["normalizer"][i]) * 100)
            for key, selector in (("pseudo3_agreement_px", batch["pseudo_mask"][i, 26:]),
                                  ("dataset_center3_error_px", ~batch["pseudo_mask"][i, 26:])):
                selected = mask[26:] & selector
                if selected.any():
                    value = float(errors[i, 26:][selected].mean())
                    totals[key].append(value)
                    per_dataset[batch["dataset"][i]][key].append(value)
    by_dataset = {name: {**{key: float(np.mean(values)) for key, values in entries.items()},
                         "evaluated_faces": len(entries["gt26_pixel_error"])}
                  for name, entries in per_dataset.items()}
    return {**{key: float(np.mean(values)) if values else None for key, values in totals.items()},
            "evaluated_faces": len(totals["gt26_pixel_error"]), "by_dataset": by_dataset,
            "dataset_macro_nme_percent": float(np.mean([v["gt26_bbox_nme_percent"] for v in by_dataset.values()]))}


def save_atomic(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def completed_epochs_for_resume(checkpoint):
    """Recover completed passes without dividing old updates by a NEW batch size."""
    previous = checkpoint.get("settings", {})
    old_steps = previous.get("steps_per_epoch", 0)
    if previous.get("epochs") is None or previous.get("sampling") != "uniform" or old_steps < 1:
        raise ValueError("Epoch resume requires a checkpoint from uniform epoch training")
    updates = checkpoint.get("trained_steps", 0)
    if "completed_epochs" not in checkpoint:
        # Legacy checkpoint: batch size was constant throughout its history.
        if updates % old_steps:
            raise ValueError("Resume from an epoch-boundary last.pt; current checkpoint is mid-epoch")
        return updates // old_steps
    completed = checkpoint["completed_epochs"]
    expected = previous.get("start_step", 0) + (completed - previous.get("start_epoch", 0)) * old_steps
    if (not isinstance(completed, int) or completed < previous.get("start_epoch", 0)
            or checkpoint.get("steps_in_epoch") != 0 or updates != expected):
        raise ValueError("Checkpoint epoch/update counters are inconsistent or not at an epoch boundary")
    return completed


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=here / "data/lp_aflw2000_wflw29.json")
    p.add_argument("--init", type=Path, default=here / "checkpoints/pretrained/initialized29.pt")
    p.add_argument("--resume", type=Path, help="Resume into a NEW --run-name; steps/epochs specify the total target")
    p.add_argument("--run-name", default="mixed29")
    p.add_argument("--sampling", choices=("auto", "balanced", "balanced-batch", "uniform"), default="auto")
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="Total updates; legacy step-based training")
    duration.add_argument("--epochs", type=int, help="Complete shuffled passes through training data (default: 1000)")
    p.add_argument("--require-complete-review", action="store_true",
                   help="Reject partial-review manifests for full-dataset training")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--val-batch-size", type=int, help="Defaults to training batch size")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=2, help="Batches prepared ahead per CPU worker")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pseudo-weight", type=float, default=.25)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.steps is None and args.epochs is None:
        args.epochs = 1000
    if args.epochs is not None:
        if args.epochs < 1:
            p.error("--epochs must be positive")
        if args.sampling not in ("auto", "uniform"):
            p.error("--epochs requires --sampling uniform: every training image is visited once per epoch")
        args.sampling = "uniform"
    if args.val_batch_size is None:
        args.val_batch_size = args.batch_size
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        p.error("Use a simple run name containing letters, digits, underscores or hyphens")
    if min(args.steps if args.steps is not None else 1, args.batch_size, args.val_batch_size, args.prefetch_factor,
           args.log_every, args.eval_every, args.threads) < 1 or args.workers < 0:
        p.error("Invalid step/batch/log/evaluation/worker count")
    if args.lr <= 0 or args.pseudo_weight < 0:
        p.error("Invalid learning rate or pseudo-label weight")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable in this environment; use --device cpu for a small smoke test")
    out = here / "checkpoints" / args.run_name
    results = root / "RESULT/MediaPipe/blazeface29" / args.run_name
    if out.exists() or results.exists():
        p.error("Run folder exists; use another --run-name to preserve existing work")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if not args.manifest.is_file():
        p.error(f"Missing manifest {args.manifest}. Run select_training_data.py after preparing mixed29_all.json, or use train_full_1000epochs.sh")
    train = LandmarkDataset(args.manifest, "train")
    val = LandmarkDataset(args.manifest, "val")
    if args.require_complete_review and (train.manifest.get("partial_review", True)
                                        or train.manifest.get("pending_review", 1)):
        p.error("Full-data training requires completed image review; finish mixed_reviews.csv and rebuild mixed29.json")
    if not len(train) or not len(val):
        p.error("Need both train and validation source groups; prepare a larger selection")
    # Avoid silently training on an image that was changed after teacher labeling.
    for row in train.manifest["samples"]:
        if hashlib.sha256(Path(row["image"]).read_bytes()).hexdigest() != row["image_sha256"]:
            p.error(f"Image changed after label generation: {row['image']}")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    model, initial = load_model(args.resume or args.init, args.device)
    if model.num_points != 29 or initial.get("schema") not in (SCHEMA, MIXED_SCHEMA):
        p.error("Expected the 29-point checkpoint and matching point schema")
    if args.resume and initial["schema"] != train.manifest["schema"]:
        p.error("Resume requires matching target definitions; use --init to initialize a new experiment")
    if initial["provenance"]["detector_sha256"] != train.manifest["teacher_provenance"]["detector_sha256"]:
        p.error("Checkpoint and pseudo-label teacher differ")
    if args.resume and initial.get("manifest_sha256") != manifest_hash:
        p.error("Resume requires the same manifest")
    model.train_points_only()
    optimizer = torch.optim.Adam([v for v in model.parameters() if v.requires_grad], lr=args.lr)
    start = initial.get("trained_steps", 0) if args.resume else 0
    if args.resume:
        optimizer.load_state_dict(initial["optimizer"])
    dataset_counts = Counter(r.get("dataset", "300W-LP") for r in train.rows)
    val_dataset_counts = Counter(r.get("dataset", "300W-LP") for r in val.rows)
    if train.manifest["schema"] == MIXED_SCHEMA:
        requested = set(train.manifest.get("included_datasets", ["300W", "300W-LP", "AFLW2000", "WFLW"]))
        if set(dataset_counts) != requested:
            p.error(f"Dataset selection mismatch: requested={sorted(requested)}, found={sorted(dataset_counts)}")
        missing_val = requested - set(val_dataset_counts)
        if missing_val and not train.manifest.get("partial_review", False):
            p.error(f"Need validation examples for every dataset; missing {missing_val}")
        if missing_val:
            print(f"SMALL REVIEW SUBSET: validation missing {sorted(missing_val)}; macro averages only available datasets", flush=True)
    exact_balanced = args.sampling == "balanced-batch"
    if exact_balanced and args.batch_size % len(dataset_counts):
        p.error(f"--sampling balanced-batch requires --batch-size divisible by {len(dataset_counts)}")
    balanced = args.sampling in ("balanced", "balanced-batch") or (args.sampling == "auto" and len(dataset_counts) > 1)
    sampler = WeightedRandomSampler([1/dataset_counts[r.get("dataset", "300W-LP")] for r in train.rows],
                                    len(train), replacement=True) if balanced else None
    loader_options = dict(num_workers=args.workers, pin_memory=args.device == "cuda")
    if args.workers:
        # Keep worker processes alive across short sampling cycles/evaluations.
        loader_options.update(persistent_workers=True, prefetch_factor=args.prefetch_factor)
    train_loader = (DataLoader(train, batch_sampler=BalancedDatasetBatchSampler(train.rows, args.batch_size, args.seed),
                              **loader_options) if exact_balanced else
                    DataLoader(train, batch_size=args.batch_size, shuffle=not balanced, sampler=sampler, **loader_options))
    loaders = {"train": train_loader,
               "val": DataLoader(val, batch_size=args.val_batch_size, shuffle=False, **loader_options)}
    steps_per_epoch = len(train_loader)
    start_epoch = 0
    if args.epochs is not None:
        if args.resume:
            try:
                start_epoch = completed_epochs_for_resume(initial)
            except ValueError as error:
                p.error(str(error))
        args.steps = start + (args.epochs - start_epoch) * steps_per_epoch
    if start >= args.steps:
        p.error("Training target must exceed the checkpoint's completed step count")
    out.mkdir(parents=True)
    results.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(train_faces=len(train), val_faces=len(val), manifest_sha256=manifest_hash,
                    steps_per_epoch=steps_per_epoch, start_epoch=start_epoch, start_step=start,
                    frozen="backbone, box heads, classification heads", schema=train.manifest["schema"],
                    dataset_counts=dict(dataset_counts), val_dataset_counts=dict(val_dataset_counts), balanced_sampling=balanced,
                    exact_dataset_quota=(args.batch_size // len(dataset_counts) if exact_balanced else None),
                    persistent_workers=bool(args.workers),
                    pending_review=train.manifest.get("pending_review", 0),
                    review_policy=train.manifest.get("review_policy", "reviewed"),
                    appearance_filtering=train.manifest.get("appearance_filtering", True),
                    selection_policy=train.manifest.get("selection_policy", {}),
                    rejected_before_training=len(train.manifest["rejected"]),
                    visibility_masked=train.manifest["visibility_masked"],
                    protocol="teacher-detectable held-out sources; original-pixel error; sqrt(GT bbox area) NME")
    (results / "config.json").write_text(json.dumps(settings, indent=2))
    print(f"Device={args.device}; train={len(train)}, val={len(val)}; head-only training", flush=True)
    if args.epochs is not None:
        print(f"Completed={start_epoch} epochs; remaining={args.epochs - start_epoch} epochs x "
              f"{steps_per_epoch} steps; target cumulative updates={args.steps}; "
              "every training sample once per epoch; validation at every epoch end", flush=True)
        if args.resume:
            print(f"[RESUME] {args.resume}: step={start}, completed epochs={start_epoch}; "
                  f"batch {initial['settings']['batch_size']} -> {args.batch_size}; "
                  f"optimizer restored, lr={[g['lr'] for g in optimizer.param_groups]}", flush=True)
    print(f"Training datasets={dict(dataset_counts)}; balanced sampling={balanced}", flush=True)
    if exact_balanced:
        print(f"Each batch: {args.batch_size // len(dataset_counts)} samples per dataset, {args.batch_size} total; one shared model update", flush=True)
    print(f"DataLoader workers={args.workers} per loader; persistent={bool(args.workers)}; "
          f"validation batch={args.val_batch_size}", flush=True)
    if train.manifest.get("review_policy") == "all":
        print("Manual appearance review disabled: unreviewed/rejected faces may be included; train/val/test splits remain separate.", flush=True)
    elif train.manifest.get("pending_review", 0):
        print(f"PARTIAL REVIEW: {train.manifest['pending_review']} unreviewed images are excluded", flush=True)
    if train.manifest.get("selection_policy"):
        print(f"Dataset filters: {train.manifest['selection_policy']}", flush=True)
    print(f"Parameters: all={sum(v.numel() for v in model.parameters()):,}; "
          f"trainable={sum(v.numel() for v in model.parameters() if v.requires_grad):,}", flush=True)
    if not train.manifest["visibility_masked"]:
        print("Visibility unknown: all annotated GT26 are supervised, including hidden-side labels.", flush=True)
    if len(train) < 100:
        print("Small demonstration dataset: use this run to check code, not to assess generalization.", flush=True)
    metrics = []
    columns = ["step", "epoch", "gt26_pixel_error", "gt26_bbox_nme_percent", "pseudo3_agreement_px",
               "dataset_center3_error_px", "evaluated_faces", "dataset_macro_nme_percent"]
    dataset_metrics = []
    frozen_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "_points." not in k}
    def epoch_at(step):
        return start_epoch + (step - start) / steps_per_epoch if args.epochs is not None else None

    def record_evaluation(step):
        row = {"step": step, "epoch": epoch_at(step),
               **evaluate(model, loaders["val"], args.device)}
        for name, values in row.pop("by_dataset").items():
            dataset_metrics.append({"step": step, "epoch": row["epoch"], "dataset": name, **values})
        with (results / "evaluation_by_dataset.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["step", "epoch", "dataset", "gt26_pixel_error", "gt26_bbox_nme_percent",
                                              "pseudo3_agreement_px", "dataset_center3_error_px", "evaluated_faces"])
            w.writeheader(); w.writerows(dataset_metrics)
        metrics.append(row)
        with (results / "evaluation.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(metrics)
        print(f"[EVAL {step}] GT26={row['gt26_pixel_error']:.3f}px; "
              f"bbox NME={row['gt26_bbox_nme_percent']:.4f}%; "
              f"dataset macro NME={row['dataset_macro_nme_percent']:.4f}%; "
              f"pseudo3 agreement={row['pseudo3_agreement_px']}px; "
              f"native/derived centers={row['dataset_center3_error_px']}px", flush=True)
        return row["dataset_macro_nme_percent"]
    baseline_nme = record_evaluation(start)
    # Every run has its own best, including the resumed baseline checkpoint.
    best = baseline_nme
    def state(step):
        return {"model": model.state_dict(), "num_points": 29, "schema": train.manifest["schema"],
                "provenance": initial["provenance"], "trained_steps": step,
                "status": "point_heads_trained" if step else "initialized",
                "optimizer": optimizer.state_dict(), "best_val_nme": best,
                "completed_epochs": start_epoch + (step - start) // steps_per_epoch if args.epochs else None,
                "steps_in_epoch": (step - start) % steps_per_epoch if args.epochs else None,
                "manifest_sha256": manifest_hash, "settings": settings}
    # Baseline can remain best if all training evaluations deteriorate.
    save_atomic(out / "best.pt", state(start))
    iterator = iter(loaders["train"]) if args.epochs is None else None
    started = time.monotonic()
    rolling = []
    rolling_images = 0
    rolling_seconds = 0.
    with (results / "loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "mean_loss_since_last_log", "epoch", "train_images_per_second", "train_seconds_since_last_log"])
        for step in range(start + 1, args.steps + 1):
            iteration_started = time.monotonic()
            local_step = step - start
            # Dedicated epoch seed also makes resumed epoch shuffles reproducible.
            if args.epochs is not None and (local_step - 1) % steps_per_epoch == 0:
                torch.manual_seed(args.seed + start_epoch + (local_step - 1) // steps_per_epoch)
                iterator = iter(loaders["train"])
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loaders["train"])
                batch = next(iterator)
            model.train()
            reg, _ = model(batch["image"].to(args.device, non_blocking=True))
            _, points = decode(reg)
            loss = point_loss(points, batch["points"].to(args.device), batch["mask"].to(args.device),
                              batch["weights"].to(args.device), args.pseudo_weight,
                              batch["pseudo_mask"].to(args.device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; aborting before checkpoint update")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            rolling.append(float(loss.detach()))
            rolling_images += len(batch["image"])
            rolling_seconds += time.monotonic() - iteration_started
            epoch_end = args.epochs is not None and local_step % steps_per_epoch == 0
            if step % args.log_every == 0 or step == args.steps or epoch_end:
                mean_loss = sum(rolling) / len(rolling)
                rolling.clear()
                images_per_second = rolling_images / max(rolling_seconds, 1e-9)
                writer.writerow([step, mean_loss, epoch_at(step), images_per_second, rolling_seconds])
                rolling_images = 0
                rolling_seconds = 0.
                f.flush()
                elapsed = time.monotonic() - started
                eta = elapsed / (step - start) * (args.steps - step)
                progress = (f"Epoch {start_epoch + (local_step - 1) // steps_per_epoch + 1}/{args.epochs} "
                            f"batch {(local_step - 1) % steps_per_epoch + 1}/{steps_per_epoch}; "
                            if args.epochs else "")
                print(f"{progress}Step {step}/{args.steps} loss={mean_loss:.6f} "
                      f"train={images_per_second:.1f}img/s ETA={eta / 60:.1f}min", flush=True)
            if epoch_end or (args.epochs is None and (step % args.eval_every == 0 or step == args.steps)):
                value = record_evaluation(step)
                if value < best:
                    best = value
                    save_atomic(out / "best.pt", state(step))
                    print(f"[BEST] validation NME={best:.4f}% -> {out / 'best.pt'}", flush=True)
                save_atomic(out / "last.pt", state(step))
    for key, value in frozen_before.items():
        torch.testing.assert_close(model.state_dict()[key].cpu(), value, rtol=0, atol=0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    xkey = "epoch" if args.epochs else "step"
    ax.plot([r[xkey] for r in metrics], [r["dataset_macro_nme_percent"] for r in metrics], marker="o", label="Dataset macro average")
    for name in sorted({r['dataset'] for r in dataset_metrics}):
        rows = [r for r in dataset_metrics if r['dataset']==name]
        ax.plot([r[xkey] for r in rows], [r['gt26_bbox_nme_percent'] for r in rows], label=name, alpha=.65)
    ax.legend()
    ax.set(xlabel="Epoch" if args.epochs else "Training step", ylabel="Validation GT26 bbox NME (%)", title="Held-out sources; per-dataset curves and macro average")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(results / "validation_nme.png", dpi=160)
    plt.close(fig)
    print(f"Checkpoints: {out}\nMetrics/graph: {results}\nFrozen detector weights verified unchanged.")


if __name__ == "__main__":
    main()
