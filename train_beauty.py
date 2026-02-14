"""Train ResNet18 beauty prediction model on SCUT-FBP5500 dataset.

Usage:
    python train_beauty.py                     # defaults: archive.zip in current dir
    python train_beauty.py --zip path/to.zip   # custom zip path
    python train_beauty.py --epochs 30         # more epochs

Saves trained weights to models/resnet18_beauty.pth
"""

import argparse
import io
import os
import random
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


class SCUTDataset(Dataset):
    """Reads images directly from the zip archive."""

    def __init__(self, zip_path, filenames, ratings, transform=None):
        self.zip_path = zip_path
        self.filenames = filenames
        self.ratings = ratings
        self.transform = transform
        self._zf = None

    def _get_zip(self):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path, "r")
        return self._zf

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        zf = self._get_zip()
        img_path = f"Images/Images/{self.filenames[idx]}"
        img_data = zf.read(img_path)
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        if self.transform:
            img = self.transform(img)
        rating = torch.tensor(self.ratings[idx], dtype=torch.float32)
        return img, rating


def load_labels(zip_path):
    """Load labels.txt from the zip archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        data = zf.read("labels.txt").decode("utf-8")
    filenames, ratings = [], []
    for line in data.strip().split("\n"):
        parts = line.strip().split()
        filenames.append(parts[0])
        ratings.append(float(parts[1]))
    return filenames, ratings


def train():
    parser = argparse.ArgumentParser(description="Train beauty prediction model")
    parser.add_argument("--zip", default="archive.zip", help="Path to SCUT-FBP5500 zip")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load labels
    zip_path = os.path.abspath(args.zip)
    print(f"Loading labels from {zip_path} ...")
    filenames, ratings = load_labels(zip_path)
    print(f"Total samples: {len(filenames)}")
    print(f"Rating range: {min(ratings):.2f} - {max(ratings):.2f}, mean: {np.mean(ratings):.2f}")

    # 60/40 train/val split
    indices = list(range(len(filenames)))
    random.shuffle(indices)
    split = int(0.6 * len(indices))
    train_idx, val_idx = indices[:split], indices[split:]

    train_files = [filenames[i] for i in train_idx]
    train_ratings = [ratings[i] for i in train_idx]
    val_files = [filenames[i] for i in val_idx]
    val_ratings = [ratings[i] for i in val_idx]
    print(f"Train: {len(train_files)}, Val: {len(val_files)}")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = SCUTDataset(zip_path, train_files, train_ratings, train_transform)
    val_ds = SCUTDataset(zip_path, val_files, val_ratings, val_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    # Model: ResNet18 pretrained, replace final fc
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_pc = -1.0
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "resnet18_beauty.pth")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        train_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).squeeze(1)
            loss = criterion(preds, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_ds)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).squeeze(1)
                loss = criterion(preds, labels)
                val_loss += loss.item() * imgs.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        val_loss /= len(val_ds)

        pc, _ = pearsonr(all_preds, all_labels)
        mae = np.mean(np.abs(np.array(all_preds) - np.array(all_labels)))

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:2d}/{args.epochs}  lr={lr:.5f}  "
              f"train_mse={train_loss:.4f}  val_mse={val_loss:.4f}  "
              f"val_mae={mae:.4f}  val_pc={pc:.4f}")

        # Save best model by Pearson correlation
        if pc > best_pc:
            best_pc = pc
            torch.save(model.state_dict(), out_path)
            print(f"  -> Saved best model (PC={pc:.4f}) to {out_path}")

        scheduler.step()

    print(f"\nTraining complete. Best Pearson correlation: {best_pc:.4f}")
    print(f"Model saved to: {out_path}")


if __name__ == "__main__":
    train()
