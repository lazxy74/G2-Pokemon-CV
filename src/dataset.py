from torch.utils.data import Dataset
import torch
from PIL import Image
import pandas as pd
from pathlib import Path
import config
import logging


class PokemonMultiLabelDataset(Dataset):
    def __init__(self, csv_path, image_root, transform=None):
        ## 初始化
        self.df = pd.read_csv(csv_path)
        self.image_root = Path(image_root)
        self.transform = transform
        self.image_paths = {}
        self._preload_image_paths()

        logging.info(f"数据集初始化: {len(self.df)}个样本")
        logging.info(f"预加载图片: {len(self.image_paths)}张")

    def _preload_image_paths(self):
        ## 预加载图片路径
        for img_path in self.image_root.rglob("*.png"):
            self.image_paths[img_path.stem.lower()] = img_path

    def __len__(self):
        ## 返回数据集总长
        return len(self.df)

    def __getitem__(self, idx):
        ## 根据索引返回图像+标签
        idx_row_data = self.df.iloc[idx]
        name = idx_row_data['Name'].lower()
        type_idx = {t: i for i, t in enumerate(config.TYPES)}

        img_path = self.image_paths[name]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        labels = idx_row_data['Labels'].split(',')
        target = torch.zeros(len(config.TYPES))
        for label in labels:
            if label in type_idx:
                target[type_idx[label]] = 1.0

        return image, target



