"""Frozen Google ImageNet-21K ViT-B/16 on the CIFAR-10 transfer split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .calibrate import emit, fit_public_head
from .common import load_data
from .data import digest, make_splits

VIT_ROOT = Path(__file__).resolve().parents[2] / "ZO-Muon" / "vit"
CHECKPOINT_URL = "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz"
CHECKPOINT_SHA256 = "ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d"


def load_vit(path, device, *, num_classes=10):
    if digest(path) != CHECKPOINT_SHA256:
        raise ValueError(f"Expected Google ImageNet-21K ViT-B_16.npz from {CHECKPOINT_URL}")
    # The vendored code imports models.configs by its top-level name.
    sys.path.insert(0, str(VIT_ROOT))
    try:
        from models import modeling
    finally:
        sys.path.pop(0)
    if Path(modeling.__file__).resolve().parent != VIT_ROOT / "models":
        raise ImportError("Expected the ZO-Muon/vit/models implementation")
    model = modeling.VisionTransformer(modeling.CONFIGS["ViT-B_16"], img_size=224,
                                       zero_head=True, num_classes=num_classes)
    with np.load(path, allow_pickle=False) as weights:
        model.load_from(weights)
    return model.eval().requires_grad_(False).to(device)


def transform(image):
    # PIL Resize + ToTensor + Normalize, as in ZO-Muon's CIFAR evaluation.
    rgb = Image.fromarray(image.transpose(1, 2, 0))
    rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float()
    return (pixels / 255.0 - 0.5) / 0.5


@torch.no_grad()
def extract_cls(model, images, labels, indices, batch_size, device, name):
    features = []
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        batch = torch.stack([transform(images[i]) for i in ids])
        tokens, _ = model.transformer(batch.to(device))
        cls = tokens[:, 0].contiguous().cpu().double()
        if cls.shape != (len(ids), 768) or not torch.isfinite(cls).all():
            raise ArithmeticError("Invalid ViT-B/16 CLS features")
        features.append(cls)
        count = start + len(ids)
        if start == 0 or count == len(indices) or count // 500 != start // 500:
            emit("feature_progress", split=name, samples=count, total=len(indices))
    return torch.cat(features), torch.as_tensor(labels[indices], dtype=torch.long)


def run(a):
    root = Path(a.output)
    if root.exists():
        raise FileExistsError(f"Choose a new output directory: {root}")
    archive, split, _ = load_data(a.archive, a.splits, include_test=False)
    images, labels = archive["train"]
    groups = make_splits(labels, 500, 500, 20261109)
    if any(split["indices"][k] != ids for k, ids in groups.items()):
        raise ValueError("Expected the original 500/500 per class split (seed 20261109)")
    model = load_vit(a.checkpoint, a.device)
    root.mkdir(parents=True, mode=0o700)
    meta = dict(checkpoint_sha256=CHECKPOINT_SHA256, split_sha256=digest(a.splits),
                archive_sha256=archive["archive_sha256"], classes=split["classes"],
                backbone="ViT-B_16 imagenet21k", feature="final normalized CLS",
                resize="224 bilinear", mean=0.5, std=0.5)
    emit("feature_extraction_started", device=a.device, **meta)
    data = {}
    for name in ("public", "val"):
        data[name] = extract_cls(model, images, labels, groups[name],
                                 a.feature_batch_size, a.device, name)
    # Keep the two small feature matrices for independent checks of the selected head.
    torch.save(dict(meta=meta, **data), root / "features.pt")
    torch.set_num_threads(1)
    best, rows = fit_public_head(*data["public"], *data["val"], a)
    torch.save(dict(format="cifar10_vit21k_head_v1", **meta,
                    weight=best["weight"], bias=best["bias"],
                    selected_epoch=best["epoch"]), root / "head.pt")
    selected = rows[best["epoch"] - 1]
    report = dict(status="completed", options=vars(a), **meta, epochs=rows,
                  selection="lowest validation CE", selected=selected,
                  public_samples=len(groups["public"]), validation_samples=len(groups["val"]),
                  backbone_updates=0, official_test_read=False)
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    emit("complete", report=str(root / "report.json"), selected=selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "splits", "checkpoint", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    p.add_argument("--feature-batch-size", type=int, default=64)
    p.set_defaults(epochs=20, lr=0.01, train_batch_size=128, seed=20261109)
    a = p.parse_args()
    if a.feature_batch_size < 1:
        p.error("feature batch size must be positive")
    run(a)


if __name__ == "__main__":
    main()
