"""Shared pieces of the Lightning DataModules: split handling, loaders and RGB-D loading."""
import os
import random

import lightning as L
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from nutrition5k.config import (
    DATA_DIR,
    DEPTH_MAX,
    DISH_IDS_SUBDIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_SUBDIR,
    METADATA_SUBDIR,
)
from nutrition5k.helpers import build_samples, load_metadata, load_split_ids, resolve_split_map

BATCH_SIZE = 16
IMAGE_SIZE = 224
NUM_WORKERS = 0


def load_rgb_depth(item, image_size, train):
    """Resized, ImageNet-normalised RGB [3,S,S] and depth in [0,1] [1,S,S]; random h-flip if train."""
    img = Image.open(item["image_path"]).convert("RGB")
    depth = np.array(Image.open(item["depth_path"]), dtype=np.float32) / DEPTH_MAX
    depth = torch.from_numpy(depth).unsqueeze(0)

    img = TF.resize(img, [image_size, image_size])
    depth = TF.resize(depth, [image_size, image_size], antialias=True)

    if train and random.random() < 0.5:
        img = TF.hflip(img)
        depth = TF.hflip(depth)

    img = TF.to_tensor(img)
    img = TF.normalize(img, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return img, depth.clamp(0, 1)


class SplitDataModule(L.LightningDataModule):
    """train / val / test DataModule over the Nutrition5k overhead split files.

    Subclasses set ``needs_labels`` / ``needs_depth`` and implement ``make_dataset``.
    """

    needs_labels = True
    needs_depth = False

    def __init__(
        self,
        data_dir=None,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        image_size=IMAGE_SIZE,
    ):
        super().__init__()
        self.data_dir = str(DATA_DIR if data_dir is None else data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def make_dataset(self, samples, train):
        raise NotImplementedError

    def setup(self, stage=None):
        images_root = os.path.join(self.data_dir, *IMAGES_SUBDIR)
        labels = load_metadata(os.path.join(self.data_dir, METADATA_SUBDIR)) if self.needs_labels else None
        split_map = resolve_split_map(os.path.join(self.data_dir, DISH_IDS_SUBDIR))

        def dataset(split, train):
            samples = build_samples(
                load_split_ids(split_map[split]), images_root, labels, with_depth=self.needs_depth
            )
            return self.make_dataset(samples, train)

        if stage in (None, "fit"):
            self.train_ds = dataset("train", train=True)
            self.val_ds = dataset("val", train=False)
        if stage in (None, "test", "fit"):
            self.test_ds = dataset("test", train=False)

    def _loader(self, ds, shuffle):
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers)

    def train_dataloader(self):
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_ds, shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test_ds, shuffle=False)
