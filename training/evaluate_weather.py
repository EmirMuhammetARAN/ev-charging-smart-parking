"""Compare the baseline and weather-robust models on clean, rainy, foggy and dusky validation images.

    python training/evaluate_weather.py                           # conf=0.001, NMS IoU=0.70 (Ultralytics default)
    python training/evaluate_weather.py --protocol operational    # conf=0.25, NMS IoU=0.60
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
DATASETS = {"Clean": "dataset v3", "Rain": "rain_test", "Fog": "fog_test", "Dusk": "dusk_test"}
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
    parser = argparse.ArgumentParser(description="Evaluate weather robustness")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="benchmark")
    parser.add_argument("--device", default="0", help="CUDA device index or cpu")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()

    rows = []
    for name in args.models:
        weights = ROOT / "runs" / MODELS[name] / "weights" / "best.pt"
        if not weights.exists():
            print(f"Skipping {name}: {weights} not found")
            continue
        model = YOLO(str(weights))
        rows.append((name, [map50(model, d, args.device, PROTOCOLS[args.protocol]) for d in DATASETS.values()]))

    print(f"\nmAP50, {args.protocol} {PROTOCOLS[args.protocol]}")
    print(f"{'Model':<16}" + "".join(f"{name:>8}" for name in DATASETS))
    for name, scores in rows:
        print(f"{name:<16}" + "".join(f"{score:>8.2f}" for score in scores))


if __name__ == "__main__":
    main()
