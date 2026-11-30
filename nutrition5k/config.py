"""Project-wide paths and constants shared by baseline/ and sota/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "nutrition5k"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = ROOT / "runs"

# sub-paths inside a Nutrition5k data dir
METADATA_SUBDIR = "metadata"
DISH_IDS_SUBDIR = "dish_ids"
IMAGES_SUBDIR = ("imagery", "realsense_overhead")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEPTH_MAX = 4000.0  # depth_raw.png units (1e-4 m) -> [0, 1] scale used by the baseline

# order of the 5 targets used by sota/ (kcal, mass, fat, carb, protein)
TARGET_NAMES = ("kcal", "mass", "fat", "carb", "protein")
METADATA_KEYS = ("calories", "total_mass", "total_fat", "total_carb", "total_protein")
MACRO_KEYS = ("total_fat", "total_carb", "total_protein")
KCAL_PER_GRAM = (9.0, 4.0, 4.0)  # fat, carb, protein
