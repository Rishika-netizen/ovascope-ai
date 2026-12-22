import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class OvarianSegDataset(Dataset):
    """PyTorch Dataset for MMOTU 2D ovarian ultrasound segmentation."""

    def __init__(self, pairs, img_size=384, transform=None):
        self.pairs = pairs
        self.img_size = img_size
        self.transform = transform
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Enhance low-contrast ultrasound boundaries against speckle noise
        img = self.clahe.apply(img)

        # INTER_NEAREST preserves crisp binary mask labels
        img = cv2.resize(img, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented["image"], augmented["mask"]

        # Convert grayscale to 3-channel tensor for ImageNet-pretrained encoders
        img = np.stack([img, img, img], axis=0).astype(np.float32) / 255.0
        mask = mask[None, :, :]
        return torch.tensor(img), torch.tensor(mask)
