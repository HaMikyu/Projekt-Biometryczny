"""RGB -> depth map (no labels needed)."""
from torch.utils.data import Dataset

from nutrition5k.datamodule import SplitDataModule, load_rgb_depth


class Nutrition5kDepthDataset(Dataset):
    def __init__(self, samples, image_size=224, train=False):
        self.samples = samples
        self.image_size = image_size
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img, depth = load_rgb_depth(item, self.image_size, self.train)
        return img, depth, item["dish_id"]


class Nutrition5kDepthDataModule(SplitDataModule):
    needs_labels = False
    needs_depth = True

    def make_dataset(self, samples, train):
        return Nutrition5kDepthDataset(samples, image_size=self.image_size, train=train)


if __name__ == "__main__":
    dm = Nutrition5kDepthDataModule(batch_size=4)
    dm.setup("fit")
    n_train, n_val = len(dm.train_ds), len(dm.val_ds)
    print(f"data_dir: {dm.data_dir}")
    print(f"train samples: {n_train}, val samples: {n_val}")

    if n_train == 0 and n_val == 0:
        print("Brak probek RGB+depth. Sprawdz depth_raw.png w data/nutrition5k/imagery/realsense_overhead.")
    else:
        loader = dm.train_dataloader() if n_train > 0 else dm.val_dataloader()
        images, depths, dish_ids = next(iter(loader))
        print(f"images shape: {tuple(images.shape)}")
        print(f"depths shape: {tuple(depths.shape)}")
        print(f"dish_ids peek: {list(dish_ids[:3])}")
        print(f"depth min/max: {depths.min().item():.4f} / {depths.max().item():.4f}")
