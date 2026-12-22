"""Build the rain robustness set: the validation images of dataset v3 under synthetic heavy rain.

Reads datasets/dataset v3 and writes datasets/rain_test.
"""

import random
import shutil
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml

SEED = 42
DATASETS = Path(__file__).resolve().parent.parent / "datasets"
SOURCE = DATASETS / "dataset v3"
TARGET = DATASETS / "rain_test"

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


def main():
    (TARGET / "images").mkdir(parents=True, exist_ok=True)
    shutil.copytree(SOURCE / "valid" / "labels", TARGET / "labels", dirs_exist_ok=True)

    paths = sorted((SOURCE / "valid" / "images").iterdir())
    for index, path in enumerate(paths):
        # One seed per image, so an image always gets the same rain
        random.seed(SEED + index)
        np.random.seed(SEED + index)
        RAIN.set_random_seed(SEED + index)
        cv2.imwrite(str(TARGET / "images" / path.name), RAIN(image=cv2.imread(str(path)))["image"])

    names = yaml.safe_load((SOURCE / "data.yaml").read_text(encoding="utf-8"))["names"]
    config = {"train": "images", "val": "images", "names": names}
    (TARGET / "data.yaml").write_text(yaml.dump(config), encoding="utf-8")
    print(f"{TARGET}: {len(paths)} images")


if __name__ == "__main__":
    main()
