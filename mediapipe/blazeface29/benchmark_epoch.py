"""Time one training epoch without evaluation or saving updated model weights.

Uses the same data preprocessing, frozen detector, point loss and Adam updates
as train.py. Includes worker startup, image loading, transfers and optimization.
Model/manifest loading is outside the timer. No result/checkpoint files are made.
"""
import argparse
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import LandmarkDataset
from geometry import decode
from model import load_model
from schema import SCHEMA, MIXED_SCHEMA
from train import point_loss


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=here / "data/mixed29_all.json")
    parser.add_argument("--checkpoint", type=Path,
                        help="Default: newest last.pt from the existing batch-64/256 full-data runs")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()
    if min(args.batch_size, args.prefetch_factor, args.threads, args.log_every) < 1 or args.workers < 0:
        parser.error("Batch size, prefetch, threads and log interval must be positive; workers >= 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu only for a functionality check")
    if args.checkpoint is None:
        candidates = [here / "checkpoints" / run / "last.pt"
                      for run in ("mixed29_full_10000epochs", "mixed29_batch256")]
        candidates = [p for p in candidates if p.is_file()]
        if not candidates:
            parser.error("No trained last.pt found; specify --checkpoint")
        args.checkpoint = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    if not args.manifest.is_file() or not args.checkpoint.is_file():
        parser.error("Manifest and checkpoint must exist")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    dataset = LandmarkDataset(args.manifest, "train")
    if not len(dataset):
        parser.error("Empty training split")
    model, checkpoint = load_model(args.checkpoint, args.device)
    if model.num_points != 29 or checkpoint.get("schema") not in (SCHEMA, MIXED_SCHEMA):
        parser.error("Expected a 29-point checkpoint")
    if checkpoint["provenance"]["detector_sha256"] != dataset.manifest["teacher_provenance"]["detector_sha256"]:
        parser.error("Checkpoint and dataset use different teacher detectors")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if checkpoint.get("manifest_sha256") not in (None, manifest_hash):
        parser.error("Use the same manifest as the trained checkpoint")
    settings = checkpoint.get("settings", {})
    pseudo_weight = settings.get("pseudo_weight", .25)
    model.train_points_only()
    model.train()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=settings.get("lr", 1e-3))
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    options = dict(num_workers=args.workers, pin_memory=args.device == "cuda")
    if args.workers:
        options.update(persistent_workers=True, prefetch_factor=args.prefetch_factor)
    # A separate generator fixes the shuffled order for batch-size comparisons.
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
                        generator=torch.Generator().manual_seed(args.seed), **options)
    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Device={args.device}; batch={args.batch_size}; workers={args.workers}; "
          f"training images={len(dataset)}; batches={len(loader)}", flush=True)
    print("Timing ONE training epoch (forward + backward + Adam). "
          "Evaluation and checkpoint saving disabled; updates are discarded on exit.", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    seen = 0
    started = time.perf_counter()
    for batch_index, batch in enumerate(loader, 1):
        reg, _ = model(batch["image"].to(args.device, non_blocking=True))
        _, points = decode(reg)
        loss = point_loss(points, batch["points"].to(args.device), batch["mask"].to(args.device),
                          batch["weights"].to(args.device), pseudo_weight,
                          batch["pseudo_mask"].to(args.device))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss during timing")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        # Match train.py's per-batch loss synchronization.
        loss_value = float(loss.detach())
        seen += len(batch["image"])
        if batch_index % args.log_every == 0 or batch_index == len(loader):
            elapsed = time.perf_counter() - started
            print(f"Batch {batch_index}/{len(loader)}; images={seen}/{len(dataset)}; "
                  f"loss={loss_value:.6f}; elapsed={elapsed:.2f}s; "
                  f"{seen / elapsed:.1f}img/s", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if seen != len(dataset):
        raise RuntimeError("Benchmark did not visit the full training split")
    print(f"\n[EPOCH TIME] {elapsed:.2f} seconds ({elapsed / 60:.2f} minutes)", flush=True)
    print(f"[THROUGHPUT] {seen / elapsed:.1f} images/sec; "
          f"{seen} images, {len(loader)} batches", flush=True)
    if args.device == "cuda":
        print(f"[PEAK PYTORCH MEMORY] {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB", flush=True)
    print("Finished: no checkpoint or result files saved.", flush=True)


if __name__ == "__main__":
    main()
