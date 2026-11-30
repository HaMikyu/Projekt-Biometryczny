"""RGB + depth -> macros (fat, carb, protein[, mass]); used by baseline/."""
from __future__ import annotations

from torch.utils.data import Dataset

from nutrition5k.config import MACRO_KEYS
from nutrition5k.datamodule import BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS, SplitDataModule, load_rgb_depth
from nutrition5k.helpers import macro_target


class Nutrition5kRgbDepthMacrosDataset(Dataset):
    def __init__(self, samples, image_size=IMAGE_SIZE, train=False, predict_mass=False):
        self.samples = samples
        self.image_size = image_size
        self.train = train
        self.predict_mass = predict_mass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img, depth = load_rgb_depth(item, self.image_size, self.train)
        return img, depth, macro_target(item, self.predict_mass), item["dish_id"]


class Nutrition5kRgbDepthMacrosDataModule(SplitDataModule):
    needs_depth = True

    def __init__(
        self,
        data_dir=None,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        image_size=IMAGE_SIZE,
        predict_mass=False,
    ):
        super().__init__(data_dir, batch_size, num_workers, image_size)
        self.predict_mass = predict_mass

    def make_dataset(self, samples, train):
        return Nutrition5kRgbDepthMacrosDataset(
            samples, image_size=self.image_size, train=train, predict_mass=self.predict_mass
        )

    def macro_max(self) -> float:
        """Largest training target value; sets the number of classification bins."""
        if self.train_ds is None:
            self.setup("fit")
        keys = MACRO_KEYS + (("total_mass",) if self.predict_mass else ())
        vals = [s[k] for s in self.train_ds.samples for k in keys]
        return float(max(vals)) if vals else 100.0
