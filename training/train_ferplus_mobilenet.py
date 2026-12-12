#!/usr/bin/env python3
"""Train/evaluate a small 7-class expression classifier from FER2013 + FER+ labels.

This is a research baseline. The source image mirror and its licensing must be
reviewed before redistribution or product use.
"""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
# FER+ order: neutral, happiness, surprise, sadness, anger, disgust, fear,
# contempt, unknown, NF.
FERPLUS_TO_TARGET = {0: 4, 1: 3, 2: 6, 3: 5, 4: 0, 5: 1, 6: 2}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_rows(fer_csv, ferplus_csv):
    with open(fer_csv, newline="") as f:
        fer_rows = list(csv.DictReader(f))
    with open(ferplus_csv, newline="") as f:
        plus_rows = list(csv.reader(f))
    plus_rows = plus_rows[1:]
    if len(fer_rows) != len(plus_rows):
        raise RuntimeError(f"row mismatch: FER={len(fer_rows)} FER+={len(plus_rows)}")

    rows = []
    for index, (fer, plus) in enumerate(zip(fer_rows, plus_rows)):
        votes = [int(x) for x in plus[2:12]]
        basic_votes = votes[:7]
        total_basic = sum(basic_votes)
        if total_basic == 0:
            continue
        label = FERPLUS_TO_TARGET[int(np.argmax(basic_votes))]
        # Exclude samples whose annotators mostly chose contempt/unknown/NF.
        if max(basic_votes) < max(votes[7:]) if len(votes) > 7 else False:
            continue
        usage = fer["Usage"]
        split = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}[usage]
        pixels = np.fromstring(fer["pixels"], dtype=np.uint8, sep=" ")
        if pixels.size != 48 * 48:
            continue
        rows.append((pixels.reshape(48, 48), label, split, index))
    return rows


class FerDataset(Dataset):
    def __init__(self, rows, split, train=False, limit=0):
        self.rows = [x for x in rows if x[2] == split]
        if limit:
            self.rows = self.rows[:limit]
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        pixels, label, _, _ = self.rows[index]
        image = Image.fromarray(pixels, mode="L").resize((112, 112), Image.BILINEAR)
        if self.train:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.25:
                image = Image.fromarray(np.clip(np.asarray(image, dtype=np.float32) *
                    random.uniform(0.8, 1.2), 0, 255).astype(np.uint8), mode="L")
        data = np.asarray(image, dtype=np.float32) / 255.0
        data = (data - 0.5) / 0.5
        data = np.repeat(data[None, :, :], 3, axis=0)
        return torch.from_numpy(data), torch.tensor(label, dtype=torch.long)


def make_model():
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABELS))
    return model


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss) * labels.size(0)
            correct += int((logits.argmax(1) == labels).sum())
            count += labels.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fer", required=True)
    parser.add_argument("--ferplus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    seed_everything(args.seed)
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 8)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    rows = read_rows(args.fer, args.ferplus)
    train_set = FerDataset(rows, "train", train=True, limit=args.limit_train)
    val_set = FerDataset(rows, "val", train=False, limit=args.limit_val)
    test_set = FerDataset(rows, "test", train=False, limit=args.limit_val)
    print(f"rows={len(rows)} train={len(train_set)} val={len(val_set)} test={len(test_set)}")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"))
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best = -1.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        scheduler.step()
        print(f"epoch={epoch + 1}/{args.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({"model": model.state_dict(), "labels": LABELS,
                        "val_acc": val_acc, "epoch": epoch + 1}, out.with_suffix(".pt"))
    checkpoint = torch.load(out.with_suffix(".pt"), map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_acc = run_epoch(model, test_loader, device)
    print(f"best_val_acc={checkpoint['val_acc']:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")
    model.eval().cpu()
    dummy = torch.zeros(1, 3, 112, 112)
    torch.onnx.export(model, dummy, out.with_suffix(".onnx"), input_names=["input"],
        output_names=["logits"], opset_version=12, do_constant_folding=True)
    print(f"checkpoint={out.with_suffix('.pt')}")
    print(f"onnx={out.with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
