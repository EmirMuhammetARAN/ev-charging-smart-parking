"""Build the weather-augmented training set: every clean image plus a rain, a fog and a dusk variant.

Reads datasets/dataset v3 and writes datasets/dataset_v4_augmented. Validation images stay clean.
"""

import shutil
from pathlib import Path

import albumentations as A
import cv2
import yaml

SEED = 42
DATASETS = Path(__file__).resolve().parent.parent / "datasets"
SOURCE = DATASETS / "dataset v3"
TARGET = DATASETS / "dataset_v4_augmented"

WEATHER = {
    "rain": A.Compose([
        A.RandomRain(
            slant_range=(-10, 10),
            drop_length=20,
            drop_width=1,
            drop_color=(200, 200, 200),
            blur_value=3,
            brightness_coefficient=0.85,
            rain_type="torrential",
            p=1.0,
        ),
    ], seed=SEED),
    "fog": A.Compose([
        A.RandomFog(fog_coef_range=(0.3, 0.6), alpha_coef=0.1, p=1.0),
        A.RandomBrightnessContrast(brightness_limit=(-0.15, -0.05), contrast_limit=(-0.25, -0.1), p=1.0),
    ], seed=SEED),
    "dusk": A.Compose([
        A.RandomBrightnessContrast(brightness_limit=(-0.35, -0.25), contrast_limit=(-0.15, 0.05), p=1.0),
        A.MotionBlur(blur_limit=(3, 7), p=0.4),
        A.GaussNoise(std_range=(0.02, 0.06), p=0.5),
    ], seed=SEED),
}


def main():
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            shutil.copytree(SOURCE / split / kind, TARGET / split / kind, dirs_exist_ok=True)

    images, labels = TARGET / "train" / "images", TARGET / "train" / "labels"
    for path in sorted((SOURCE / "train" / "images").iterdir()):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        for name, transform in WEATHER.items():
            augmented = transform(image=image)["image"]
            cv2.imwrite(str(images / f"{path.stem}_{name}.jpg"), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
            # The transforms do not move any object, so the clean label stays valid
            shutil.copy2(SOURCE / "train" / "labels" / f"{path.stem}.txt", labels / f"{path.stem}_{name}.txt")

    names = yaml.safe_load((SOURCE / "data.yaml").read_text(encoding="utf-8"))["names"]
    config = {"train": "train/images", "val": "valid/images", "names": names}
    (TARGET / "data.yaml").write_text(yaml.dump(config), encoding="utf-8")
    print(f"{TARGET}: {len(list(images.iterdir()))} train, {len(list((TARGET / 'valid' / 'images').iterdir()))} val images")


if __name__ == "__main__":
    main()
