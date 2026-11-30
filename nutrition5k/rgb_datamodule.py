"""RGB -> macros (fat, carb, protein[, mass])."""
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from nutrition5k.config import IMAGENET_MEAN, IMAGENET_STD
from nutrition5k.datamodule import BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS, SplitDataModule
from nutrition5k.helpers import macro_target, show_batch_images


class Nutrition5kDataset(Dataset):
    def __init__(self, samples, transform=None, predict_mass=False):
        self.samples = samples
        self.transform = transform
        self.predict_mass = predict_mass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = Image.open(item["image_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, macro_target(item, self.predict_mass), item["dish_id"]


def _transform(image_size, train):
    steps = [transforms.Resize((image_size, image_size))]
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return transforms.Compose(steps)


class Nutrition5kDataModule(SplitDataModule):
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
        self.train_tf = _transform(image_size, train=True)
        self.eval_tf = _transform(image_size, train=False)

    def make_dataset(self, samples, train):
        tf = self.train_tf if train else self.eval_tf
        return Nutrition5kDataset(samples, transform=tf, predict_mass=self.predict_mass)


if __name__ == "__main__":
    dm = Nutrition5kDataModule(batch_size=4)
    dm.setup("fit")
    n_train, n_val = len(dm.train_ds), len(dm.val_ds)
    print(f"data_dir: {dm.data_dir}")
    print(f"train samples: {n_train}, val samples: {n_val}")

    if n_train == 0 and n_val == 0:
        print("Brak probek Nutrition5k (puste train i val). Sprawdz data/nutrition5k.")
    else:
        split_name = "train" if n_train > 0 else "val"
        loader = dm.train_dataloader() if n_train > 0 else dm.val_dataloader()
        images, targets, dish_ids = next(iter(loader))
        print(f"batch from: {split_name}")
        print(f"images shape: {tuple(images.shape)}, dtype: {images.dtype}")
        print(f"targets shape: {tuple(targets.shape)}, dtype: {targets.dtype}")
        print(f"images min/max: {images.min().item():.4f} / {images.max().item():.4f}")
        print(f"dish_ids peek: {list(dish_ids[:3])}")
        print("targets peek (fat, carb, protein[, mass]):")
        print(targets[:3])
        show_batch_images(images, targets, dish_ids, n=min(4, images.shape[0]))
