import os
import albumentations as A
import cv2
import segmentation_models_pytorch as smp
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset import OvarianSegDataset


def load_pairs(img_dir, mask_dir):
    pairs = []
    for fname in sorted(os.listdir(img_dir)):
        base = os.path.splitext(fname)[0]
        mask_path = os.path.join(mask_dir, f"{base}.PNG")
        if os.path.exists(mask_path):
            pairs.append((os.path.join(img_dir, fname), mask_path))
    return pairs


def compute_dice(probs, targets, threshold=0.5, eps=1e-7):
    preds = (probs > threshold).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return ((2.0 * inter + eps) / (union + eps)).mean().item()


def train(img_dir, mask_dir, img_size=384, epochs=25, batch_size=8, save_path="best_unetpp_v3.pth"):
    pairs = load_pairs(img_dir, mask_dir)
    train_pairs, temp_pairs = train_test_split(pairs, test_size=0.30, random_state=42)
    val_pairs, _ = train_test_split(temp_pairs, test_size=0.50, random_state=42)

    train_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.88, 1.12), translate_percent=0.06, rotate=(-20, 20), p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.GaussNoise(p=0.2),
    ])

    train_loader = DataLoader(OvarianSegDataset(train_pairs, img_size, train_tf), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(OvarianSegDataset(val_pairs, img_size), batch_size=batch_size, shuffle=False, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.UnetPlusPlus(encoder_name="efficientnet-b3", encoder_weights="imagenet", in_channels=3, classes=1).to(device)

    focal_loss = smp.losses.FocalLoss(mode="binary")
    dice_loss = smp.losses.DiceLoss(mode="binary")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_dice = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss = 0.5 * focal_loss(preds, masks) + 0.5 * dice_loss(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                # 2x Test-Time Augmentation (Original + Horizontal Flip)
                p1 = torch.sigmoid(model(imgs))
                p2 = torch.flip(torch.sigmoid(model(torch.flip(imgs, dims=[3]))), dims=[3])
                val_dice += compute_dice(0.5 * (p1 + p2), masks)

        avg_loss = train_loss / len(train_loader)
        avg_dice = val_dice / len(val_loader)
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Val Dice (TTA): {avg_dice:.4f}")

        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved new best model (Val Dice: {best_dice:.4f})")


if __name__ == "__main__":
    train("/content/mmotu/MMOTU/images", "/content/mmotu/MMOTU/labels")
