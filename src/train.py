"""
Train and evaluate a traffic-sign classifier on GTSRB.

Examples
--------
    python src/train.py --model cnn --data-dir data --epochs 10
    python src/train.py --model mlp_bn --epochs 15 --lr 0.01

Run `python src/train.py --help` for all options.
"""

import argparse

import torch
import torch.nn as nn

from data import get_dataloaders
from models import build_model


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total if total else 0.0


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, num_classes = get_dataloaders(
        args.data_dir, image_size=args.image_size, batch_size=args.batch_size,
        val_split=args.val_split, seed=args.seed,
    )
    print(f"Classes: {num_classes} | train batches: {len(train_loader)} | "
          f"val batches: {len(val_loader)}")

    model = build_model(args.model, image_size=args.image_size,
                        num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:>2}/{args.epochs} | loss {epoch_loss:.4f} | "
              f"val acc {val_acc:.4f}")

    final_acc = evaluate(model, val_loader, device)
    print(f"\nFinal validation accuracy ({args.model}): {final_acc:.4f}")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"Saved weights to {args.save}")


def parse_args():
    p = argparse.ArgumentParser(description="GTSRB traffic-sign classifier")
    p.add_argument("--model", default="cnn", choices=["mlp", "mlp_bn", "cnn"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", default=None, help="optional path to save weights (.pth)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
