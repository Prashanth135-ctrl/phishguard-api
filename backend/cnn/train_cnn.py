# ============================================================
# PhishGuard AI - cnn/train_cnn.py
# Fine-tunes ResNet50 on phishing screenshots.
#
# Training config (from architecture doc 3.1):
#   Architecture: ResNet50 (ImageNet pretrained)
#   Fine-tuning: custom 3-layer head only (backbone frozen)
#   Epochs: 15
#   Input: 224×224 screenshots
#
# WHERE TO RUN: Google Colab (free GPU)
# BEFORE RUNNING: run screenshot_collector.py first
# HOW TO RUN:   python train_cnn.py
# OUTPUT:       cnn_weights.pt  (save this file!)
# TIME:         ~15 min on Colab GPU, ~60 min on laptop CPU
# ============================================================

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from cnn_model import PhishCNN

DATA_DIR    = "../data/screenshots"  # must have phishing/ and legitimate/ subfolders
WEIGHTS_OUT = "cnn_weights.pt"
EPOCHS      = 15
BATCH_SIZE  = 16
LR          = 1e-4

# Augmentation for training (helps the model generalize)
TRAIN_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.RandomCrop(224),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

VAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


if __name__ == '__main__':
    print("=" * 50)
    print("PhishGuard CNN Training")
    print("=" * 50)

    if not os.path.exists(DATA_DIR):
        print(f"ERROR: {DATA_DIR} not found.")
        print("Run: python ../screenshot_collector.py  first!")
        sys.exit(1)

    # Load dataset
    full_dataset = ImageFolder(DATA_DIR, transform=TRAIN_TRANSFORM)
    print(f"Classes found: {full_dataset.classes}")
    print(f"Total images: {len(full_dataset)}")

    if len(full_dataset) < 50:
        print("ERROR: Not enough images. Need at least 50 screenshots per class.")
        sys.exit(1)

    # 80/20 train/validation split
    n_val      = max(int(0.2 * len(full_dataset)), 10)
    n_train    = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val])
    val_set.dataset.transform = VAL_TRANSFORM

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cpu':
        print("TIP: Running on CPU will be slow. Consider using Google Colab for free GPU.")

    model = PhishCNN(freeze_backbone=True).to(device)

    # Handle class imbalance with weighted loss
    class_counts = [0, 0]
    for _, label in full_dataset:
        class_counts[label] += 1
    total   = sum(class_counts)
    weights = torch.tensor([total / max(c, 1) for c in class_counts]).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        correct = total_eval = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                pred       = model(imgs).argmax(dim=1)
                correct    += (pred == labels).sum().item()
                total_eval += labels.size(0)

        acc = correct / total_eval
        scheduler.step()

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), WEIGHTS_OUT)

        print(f"  Epoch {epoch:2d} | loss={train_loss/len(train_loader):.4f} | val_acc={acc:.4f}")

        # Unfreeze last ResNet block if accuracy is low after 10 epochs
        if epoch == 10 and best_acc < 0.75:
            print("  Val accuracy < 75%. Unfreezing last ResNet block and reducing LR to 1e-5...")
            model.unfreeze_last_block()
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=1e-5, weight_decay=1e-4
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - epoch)

    print(f"\nTraining complete!")
    print(f"Best accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)")
    print(f"Weights saved to: {WEIGHTS_OUT}")
    print("\nNEXT STEP: Download cnn_weights.pt and put it in your backend/cnn/ folder")
