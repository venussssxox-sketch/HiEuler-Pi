#!/usr/bin/env python3
"""Fine-tune the FERPlus MobileNetV2 baseline with weighted camera crops."""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from train_ferplus_mobilenet import LABELS, FERPLUS_TO_TARGET, read_rows, run_epoch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(image, train=False):
    # Match FER2013/FER+ exactly: grayscale 48x48 source, then the baseline's
    # 112x112 resize. Camera crops therefore enter the same image pipeline.
    image = image.convert("L").resize((48, 48), Image.BILINEAR).resize((112, 112), Image.BILINEAR)
    if train and random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if train and random.random() < 0.25:
        image = Image.fromarray(np.clip(np.asarray(image, dtype=np.float32) *
            random.uniform(0.8, 1.2), 0, 255).astype(np.uint8), mode="L")
    data = (np.asarray(image, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(np.repeat(data[None, :, :], 3, axis=0))


class FerRows(Dataset):
    def __init__(self, rows, split, train):
        self.rows = [x for x in rows if x[2] == split]
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        pixels, label, _, _ = self.rows[i]
        return to_tensor(Image.fromarray(pixels, mode="L"), self.train), torch.tensor(label)


class CameraRows(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return to_tensor(Image.open(path), self.train), torch.tensor(label)


def camera_items(root, val_ratio, seed):
    rng = random.Random(seed)
    train, val = [], []
    for label, name in enumerate(LABELS):
        files = sorted((Path(root) / "person01" / name / "face").glob("*.jpg"))
        rng.shuffle(files)
        cut = max(1, int(len(files) * (1.0 - val_ratio)))
        train += [(p, label) for p in files[:cut]]
        val += [(p, label) for p in files[cut:]]
    return train, val


def make_model(checkpoint):
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABELS))
    state = torch.load(checkpoint, map_location="cpu")["model"]
    model.load_state_dict(state)
    return model


def accuracy(model, loader, device):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            pred = model(images.to(device)).argmax(1).cpu()
            correct += int((pred == labels).sum()); total += labels.numel()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fer", required=True); ap.add_argument("--ferplus", required=True)
    ap.add_argument("--camera-root", required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64); ap.add_argument("--camera-weight", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args(); seed_everything(args.seed)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 8)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_rows(args.fer, args.ferplus)
    cam_train, cam_val = camera_items(args.camera_root, 0.2, args.seed)
    fer_train, fer_val = FerRows(rows, "train", True), FerRows(rows, "val", False)
    cam_train_ds, cam_val_ds = CameraRows(cam_train, True), CameraRows(cam_val, False)
    train_ds = ConcatDataset([fer_train, cam_train_ds])
    weights = [1.0] * len(fer_train) + [args.camera_weight] * len(cam_train_ds)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(ConcatDataset([fer_val, cam_val_ds]), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    fer_val_loader = DataLoader(fer_val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    cam_val_loader = DataLoader(cam_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers)
    model = make_model(args.init).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best = -1.0; out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    print(f"device={device} fer_train={len(fer_train)} camera_train={len(cam_train_ds)} fer_val={len(fer_val)} camera_val={len(cam_val_ds)} camera_weight={args.camera_weight}", flush=True)
    for epoch in range(args.epochs):
        loss, train_acc = run_epoch(model, loader, device, optimizer)
        joint = accuracy(model, val_loader, device); fer_acc = accuracy(model, fer_val_loader, device); cam_acc = accuracy(model, cam_val_loader, device)
        scheduler.step()
        score = (fer_acc + cam_acc) / 2.0
        print(f"epoch={epoch+1}/{args.epochs} loss={loss:.4f} sampled_train_acc={train_acc:.4f} joint={joint:.4f} fer_val={fer_acc:.4f} camera_val={cam_acc:.4f}", flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "labels": LABELS, "epoch": epoch + 1,
                        "fer_val_acc": fer_acc, "camera_val_acc": cam_acc,
                        "camera_weight": args.camera_weight}, out.with_suffix(".pt"))
    ckpt = torch.load(out.with_suffix(".pt"), map_location="cpu"); model.load_state_dict(ckpt["model"]); model.eval().cpu()
    dummy = torch.zeros(1, 3, 112, 112)
    torch.onnx.export(model, dummy, out.with_suffix(".onnx"), input_names=["input"], output_names=["logits"], opset_version=12, do_constant_folding=True)
    print(f"best={ckpt} checkpoint={out.with_suffix('.pt')} onnx={out.with_suffix('.onnx')}", flush=True)


if __name__ == "__main__":
    main()
