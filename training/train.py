"""Train one of the four YOLOv8 models compared in the project.

    python training/train.py v8m             # or v8n, v8m_robust, v8n_robust
    python training/train.py v8m --resume    # continue an interrupted run

All runs share the same settings, so only the architecture and the training data differ.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

# Pretrained weights, dataset folder, output folder under runs/
RUNS = {
    "v8m": ("yolov8m.pt", "dataset v3", "ev_charging_v4"),
    "v8n": ("yolov8n.pt", "dataset v3", "ev_charging_v8n"),
    "v8m_robust": ("yolov8m.pt", "dataset_v4_augmented", "ev_charging_v8m_robust"),
    "v8n_robust": ("yolov8n.pt", "dataset_v4_augmented", "ev_charging_v8n_robust"),
}


def main():
    parser = argparse.ArgumentParser(description="Train a YOLOv8 model on the EV charging dataset")
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--resume", action="store_true", help="continue from the run's last checkpoint")
    args = parser.parse_args()
    weights, dataset, name = RUNS[args.run]

    if args.resume:
        YOLO(str(ROOT / "runs" / name / "weights" / "last.pt")).train(resume=True)
        return

    YOLO(str(ROOT / weights)).train(
        data=str(ROOT / "datasets" / dataset / "data.yaml"),
        epochs=100,
        imgsz=1024,
        batch=8,
        workers=8,
        device="0",
        project=str(ROOT / "runs"),
        name=name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
