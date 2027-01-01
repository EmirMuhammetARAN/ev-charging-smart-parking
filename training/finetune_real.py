"""Train YOLOv8n on the simulation images together with openly licensed real photos.

    python training/finetune_real.py coco             # start from COCO weights
    python training/finetune_real.py sim              # start from the simulation-only YOLOv8n
    python training/finetune_real.py coco --sim-only  # control run without the real photos
    python training/finetune_real.py coco --resume    # continue an interrupted run

Photos are split by photographer, so no location is in both the training and the test part.
There is no model selection: test the last checkpoint, not best.pt.
"""

import argparse
import csv
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "datasets" / "dataset v3"
REAL = ROOT / "datasets" / "real_wikimedia"
WEIGHTS = {"coco": ROOT / "yolov8n.pt", "sim": ROOT / "runs" / "ev_charging_v8n" / "weights" / "best.pt"}

SEED = 42
TEST_PHOTOS = 45
# Accounts that belong to one photographer or show the same place
ALIASES = {"Choikwangmo9": "Choi Kwang-mo", "TeslaModelS_Signature_Japan_CHAdeMO1.jpg": "raneko", "Raneko2": "raneko"}

# The GPU is shared: this process may never take more than the limit,
# and it stops after a checkpoint when the other programs need the memory
GPU_LIMIT_GB = 4.0
MIN_FREE_GB = 1.0
EXIT_LOW_MEMORY = 3


def photographer(name):
    name = ALIASES.get(name.strip(), name.strip())
    return "Mariordo" if name.startswith("Mariordo") else name


def write_split():
    groups = defaultdict(list)
    with open(REAL / "sources.csv", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            groups[photographer(row["author"])].append(REAL / "images" / row["file"])

    # The largest group alone is a third of the photos, so it always goes to training
    largest = max(groups, key=lambda name: len(groups[name]))
    names = sorted(set(groups) - {largest})
    random.Random(SEED).shuffle(names)
    train, test = list(groups[largest]), []
    for name in names:
        (test if len(test) < TEST_PHOTOS else train).extend(groups[name])

    sim = sorted((SIM / "train" / "images").iterdir())
    lists = {"train.txt": sorted(train) + sim, "train_sim.txt": sim, "test.txt": sorted(test)}
    for name, paths in lists.items():
        (REAL / name).write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")

    classes = yaml.safe_load((SIM / "data.yaml").read_text(encoding="utf-8"))["names"]
    for name, images in {"data.yaml": "train.txt", "data_sim.yaml": "train_sim.txt"}.items():
        config = {"path": str(REAL), "train": images, "val": "test.txt", "names": classes}
        (REAL / name).write_text(yaml.dump(config), encoding="utf-8")
    print(f"Real photos: {len(train)} train, {len(test)} test. Simulation images: {len(sim)} train")
    return len(lists["train.txt"]) / len(sim)


def free_gpu_memory():
    # On Windows torch.cuda.mem_get_info() ignores the memory of other programs
    command = ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(command, text=True)) / 1024


def stop_if_memory_is_low(trainer):
    free = free_gpu_memory()
    if free < MIN_FREE_GB:
        print(f"Only {free:.1f} GB of GPU memory is free, stopping. Continue later with --resume", flush=True)
        os._exit(EXIT_LOW_MEMORY)


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8n on simulation images and real photos")
    parser.add_argument("start", choices=WEIGHTS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED, help="training seed, the photo split never changes")
    parser.add_argument("--sim-only", action="store_true", help="leave the real photos out, same number of steps")
    parser.add_argument("--resume", action="store_true", help="continue from the run's last checkpoint")
    parser.add_argument("--split-only", action="store_true", help="write the split files and exit")
    args = parser.parse_args()

    if args.split_only:
        write_split()
        return

    torch.cuda.set_per_process_memory_fraction(GPU_LIMIT_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    name = f"ev_charging_v8n_{'simonly' if args.sim_only else 'real'}_{args.start}"
    if args.seed != SEED:
        name += f"_seed{args.seed}"
    weights = ROOT / "runs" / name / "weights" / "last.pt" if args.resume else WEIGHTS[args.start]
    model = YOLO(str(weights))
    model.add_callback("on_model_save", stop_if_memory_is_low)
    if args.resume:
        model.train(resume=True)
        return

    ratio = write_split()
    model.train(
        data=str(REAL / ("data_sim.yaml" if args.sim_only else "data.yaml")),
        epochs=round(args.epochs * ratio) if args.sim_only else args.epochs,
        imgsz=1024,
        batch=4,
        workers=2,
        device="0",
        seed=args.seed,
        scale=0.9,  # cars are far larger in the photos than in the simulation
        val=False,
        project=str(ROOT / "runs"),
        name=name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
