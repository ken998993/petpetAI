import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF
import random

class DogEyeDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        # 確保圖片和標記的文件名是一一對應的
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def transform_sync(self, image, mask):
        """同步處理照片與標記圖的數據增強"""
        # 1. 統一縮放到 224x224 (U-Net 標準尺寸)
        image = TF.resize(image, (224, 224))
        mask = TF.resize(mask, (224, 224), interpolation=Image.NEAREST)

        # 2. 隨機水平翻轉 (增加數據多樣性，模仿不同角度的拍攝)
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # 3. 轉為張量
        image = TF.to_tensor(image)  # 會自動歸一化到 [0, 1]
        
        # 標記圖轉為 LongTensor，且不進行歸一化 (因為它是類別索引 0,1,2,3,4)
        mask = torch.from_numpy(np.array(mask)).long()
        
        return image, mask

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        # 假設標記圖的文件名與原圖相同
        mask_path = os.path.join(self.mask_dir, self.images[index])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") # 標記圖通常是單通道灰階圖

        image, mask = self.transform_sync(image, mask)

        return image, mask