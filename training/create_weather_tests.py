"""Build the weather test sets: the validation images of dataset v3 under synthetic heavy rain, fog and dusk.

Reads datasets/dataset v3 and writes datasets/rain_test, fog_test and dusk_test. Fog and dusk use the
filters of the training augmentation, so they favor the Robust models. Rain has its own, heavier settings.
"""

import random
import shutil
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml

from create_augmented_dataset import WEATHER

SEED = 42
DATASETS = Path(__file__).resolve().parent.parent / "datasets"
SOURCE = DATASETS / "dataset v3"

RAIN = A.RandomRain(
    slant_range=(-12, -6),
    drop_length=36,
    drop_width=1,
    drop_color=(220, 225, 235),
    blur_value=3,
    brightness_coefficient=0.78,
    rain_type="torrential",
    p=1.0,
)

CONDITIONS = {"rain": RAIN, "fog": WEATHER["fog"], "dusk": WEATHER["dusk"]}


def build(condition, transform):
    target = DATASETS / f"{condition}_test"
    (target / "images").mkdir(parents=True, exist_ok=True)
    shutil.copytree(SOURCE / "valid" / "labels", target / "labels", dirs_exist_ok=True)

    paths = sorted((SOURCE / "valid" / "images").iterdir())
    for index, path in enumerate(paths):
        # One seed per image, so an image always gets the same weather
        random.seed(SEED + index)
        np.random.seed(SEED + index)
        transform.set_random_seed(SEED + index)
        cv2.imwrite(str(target / "images" / path.name), transform(image=cv2.imread(str(path)))["image"])

    names = yaml.safe_load((SOURCE / "data.yaml").read_text(encoding="utf-8"))["names"]
    config = {"train": "images", "val": "images", "names": names}
    (target / "data.yaml").write_text(yaml.dump(config), encoding="utf-8")
    print(f"{target}: {len(paths)} images")


def main():
    for condition, transform in CONDITIONS.items():
        build(condition, transform)


if __name__ == "__main__":
    main()
