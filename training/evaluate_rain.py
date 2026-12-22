"""Compare the baseline and weather-robust models on clean and synthetic-rain validation images.

    python training/evaluate_rain.py                           # conf=0.001, NMS IoU=0.70 (Ultralytics default)
    python training/evaluate_rain.py --protocol operational    # conf=0.25, NMS IoU=0.60
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "YOLOv8m": "ev_charging_v4",
    "YOLOv8m Robust": "ev_charging_v8m_robust",
    "YOLOv8n": "ev_charging_v8n",
    "YOLOv8n Robust": "ev_charging_v8n_robust",
}
PROTOCOLS = {
    "benchmark": {"conf": 0.001, "iou": 0.70},
    "operational": {"conf": 0.25, "iou": 0.60},
}


def map50(model, dataset, device, thresholds):
    metrics = model.val(
        data=str(ROOT / "datasets" / dataset / "data.yaml"),
        imgsz=1024,
        batch=8,
        workers=0,
        device=device,
        plots=False,
        verbose=False,
        **thresholds,
    )
    return metrics.box.map50 * 100


def main():
    parser = argparse.ArgumentParser(description="Evaluate rain robustness")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="benchmark")
    parser.add_argument("--device", default="0", help="CUDA device index or cpu")
    args = parser.parse_args()

    rows = []
    for name, run in MODELS.items():
        weights = ROOT / "runs" / run / "weights" / "best.pt"
        if not weights.exists():
            print(f"Skipping {name}: {weights} not found")
            continue
        model = YOLO(str(weights))
        clean, rain = (map50(model, d, args.device, PROTOCOLS[args.protocol]) for d in ("dataset v3", "rain_test"))
        rows.append((name, clean, rain))

    print(f"\n{args.protocol} {PROTOCOLS[args.protocol]}")
    print(f"{'Model':<16}{'Clean mAP50':>12}{'Rain mAP50':>12}{'Drop':>8}")
    for name, clean, rain in rows:
        print(f"{name:<16}{clean:>12.2f}{rain:>12.2f}{clean - rain:>8.2f}")


if __name__ == "__main__":
    main()
