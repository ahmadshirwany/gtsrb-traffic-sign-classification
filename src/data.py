"""
Data loading for GTSRB traffic-sign classification.

Expects an ImageFolder-style layout under the chosen data directory, one
sub-folder per class:

    data/
        class1/  *.png | *.ppm | *.jpg
        class2/
        ...

The GTSRB dataset is public; see README.md for the download link and a note on
building a small subset. No dataset images are committed to this repository.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_dataloaders(data_dir, image_size=64, batch_size=64, val_split=0.2,
                    num_workers=0, seed=42):
    """Return (train_loader, val_loader, num_classes)."""
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),  # scales pixels to [0, 1], shape (C, H, W)
    ])
    dataset = datasets.ImageFolder(root=data_dir, transform=tfm)
    num_classes = len(dataset.classes)

    val_len = int(len(dataset) * val_split)
    train_len = len(dataset) - val_len
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return train_loader, val_loader, num_classes
