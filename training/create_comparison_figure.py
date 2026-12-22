"""Draw baseline vs. weather-robust YOLOv8m on the same rainy image (Figure 2 of the project report)."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from pipeline_v4 import FONT, EVChargingPipeline

IMAGE = ROOT / "datasets" / "rain_test" / "images" / "frame_0132_png.rf.wSIhwhfsMybgDvC5IibU.png"
OUTPUT = ROOT / "results" / "test_yagmur_sonuc.jpg"
BANNER_HEIGHT = 44

# Run folder, title, subtitle (Turkish, like the report)
PANELS = [
    ("ev_charging_v4", "(a) YOLOv8m-Baz", "Egitim: Yalnizca Temiz Veri (dataset v3)"),
    ("ev_charging_v8m_robust", "(b) YOLOv8m-Robust", "Egitim: 4x Cevre & Hava Verisi (v4-Augmented)"),
]


def draw_panel(frame, run, title, subtitle):
    pipeline = EVChargingPipeline(ROOT / "runs" / run / "weights" / "best.pt")
    annotated = pipeline.process_frame(frame)["annotated_frame"]
    panel = cv2.copyMakeBorder(annotated, BANNER_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 24, 30))
    width = panel.shape[1]
    cv2.line(panel, (0, BANNER_HEIGHT - 1), (width, BANNER_HEIGHT - 1), (50, 60, 75), 1)
    cv2.putText(panel, title, (20, 28), FONT, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    subtitle_width = cv2.getTextSize(subtitle, FONT, 0.45, 1)[0][0]
    cv2.putText(panel, subtitle, (width - subtitle_width - 20, 28), FONT, 0.45, (160, 180, 200), 1, cv2.LINE_AA)
    return panel


def main():
    frame = cv2.imread(str(IMAGE))
    if frame is None:
        raise FileNotFoundError(IMAGE)
    left, right = (draw_panel(frame, *panel) for panel in PANELS)
    divider = np.full((left.shape[0], 6, 3), 40, np.uint8)
    OUTPUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUTPUT), np.hstack([left, divider, right]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
