"""Detect plug, car and station states at an EV charging station and raise alerts.

    python app/pipeline_v4.py --source image.jpg --save output.jpg --no-show
    python app/pipeline_v4.py --source video.mp4 --wait-limit 5 --log events.csv
    python app/pipeline_v4.py --source 0    # webcam
"""

import argparse
import csv
import time
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
from ultralytics import YOLO

from monitor import StationMonitor, iou

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "runs" / "ev_charging_v4" / "weights" / "best.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
FOOTER_HEIGHT = 62

# Class name -> (object group, on-screen label, BGR color). Labels are ASCII: OpenCV fonts have no Turkish letters.
CLASSES = {
    "Fis_Bosta": ("plug", "Fis Bosta", (170, 150, 140)),
    "Fis_Takili": ("plug", "Fis Takili", (235, 180, 50)),
    "Fis_yerde": ("plug", "FIS YERDE!", (50, 50, 220)),
    "car_charging": ("car", "Sarj Olan", (220, 150, 20)),
    "car_parked": ("car", "Park Eden", (20, 140, 235)),
    "station_bosta": ("station", "Bos Slot", (110, 175, 30)),
    "station_park": ("station", "Ihlal Slot", (20, 90, 220)),
    "station_sarj": ("station", "Aktif Slot", (190, 120, 10)),
}


def suppress_overlaps(detections, threshold=0.35):
    """Keep only the most confident box when boxes of the same group overlap (e.g. car_parked and car_charging)."""
    kept = []
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        group = CLASSES[det["class_name"]][0]
        if all(CLASSES[k["class_name"]][0] != group or iou(det["bbox"], k["bbox"]) <= threshold for k in kept):
            kept.append(det)
    return kept


def text_size(text, scale):
    return cv2.getTextSize(text, FONT, scale, 1)[0]


def draw_text(image, text, origin, scale, color):
    cv2.putText(image, text, origin, FONT, scale, color, 1, cv2.LINE_AA)


def format_duration(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def show_frame(image, delay):
    """Show an image scaled down to at most 1280 px per side and return the pressed key."""
    scale = min(1.0, 1280 / max(image.shape[:2]))
    cv2.imshow("EV Sarj Istasyonu V4", cv2.resize(image, None, fx=scale, fy=scale))
    return cv2.waitKey(delay) & 0xFF


class EVChargingPipeline:
    def __init__(self, model_path=DEFAULT_MODEL, confidence=0.45):
        self.model = YOLO(str(model_path))
        if set(self.model.names.values()) != set(CLASSES):
            raise ValueError(f"{model_path} was not trained on the EV charging classes")
        self.confidence = confidence
        architecture = PureWindowsPath(self.model.ckpt["train_args"]["model"]).stem.replace("yolo", "YOLO")
        size = self.model.overrides["imgsz"]
        self.model_info = f"Model: {architecture} ({size}x{size})"
        self.model(np.zeros((64, 64, 3), np.uint8), verbose=False)  # warm-up, so the first frame is timed fairly

    def process_frame(self, frame, monitor=None, now=0.0):
        """Analyze one BGR frame and return its detections, counts, alerts, timings and annotated copy.

        A StationMonitor adds waiting times and car movement; `now` is the time of the frame in seconds.
        """
        start = time.perf_counter()
        boxes = self.model(frame, conf=self.confidence, verbose=False)[0].boxes
        inference_ms = (time.perf_counter() - start) * 1000

        detections = suppress_overlaps([
            {"class_name": self.model.names[int(cls)], "confidence": conf, "bbox": [int(v) for v in xyxy]}
            for *xyxy, conf, cls in boxes.data.tolist()
        ])
        if monitor:
            monitor.update(frame, detections, now)
        counts = dict.fromkeys(CLASSES, 0)
        for det in detections:
            counts[det["class_name"]] += 1

        alerts = []
        if counts["Fis_yerde"]:
            alerts.append(f"Guvenlik: {counts['Fis_yerde']} kablo yerde!")
        for station in monitor.overdue(now) if monitor else []:
            reason = "sarj bitti, " if station.after_charging else ""
            alerts.append(f"Istasyon {station.number}: {reason}{format_duration(now - station.since)} bekliyor")
        if counts["station_park"]:
            alerts.append(f"Park Ihlali: {counts['station_park']} arac bekliyor")

        total_ms = (time.perf_counter() - start) * 1000
        return {
            "detections": detections,
            "counts": counts,
            "alerts": alerts,
            "performance": {"inference_ms": inference_ms, "total_ms": total_ms, "fps": 1000 / total_ms},
            "annotated_frame": self._annotate(frame, detections, counts, alerts, now),
        }

    def _annotate(self, frame, detections, counts, alerts, now):
        """Draw the boxes and append a status bar below the image, so the bar never hides anything."""
        height, width = frame.shape[:2]
        canvas = cv2.copyMakeBorder(frame, 0, FOOTER_HEIGHT, 0, 0, cv2.BORDER_CONSTANT, value=(20, 24, 30))
        image = canvas[:height]

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            _, name, color = CLASSES[det["class_name"]]
            label = f"{name} {int(det['confidence'] * 100)}%"
            if det.get("moving"):
                label += " Hareketli"
            station = det.get("station")
            if station and station.state:
                label = f"#{station.number} {label} {format_duration(now - station.since)}"
            text_w, text_h = text_size(label, 0.34)
            top = max(0, y1 - text_h - 4)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            tag = image[top:top + text_h + 4, x1:x1 + text_w + 6]
            tag[:] = cv2.addWeighted(np.full_like(tag, (18, 22, 28)), 0.82, tag, 0.18, 0)
            cv2.line(image, (x1, top), (x1 + text_w + 6, top), color, 1, cv2.LINE_AA)
            draw_text(image, label, (x1 + 3, top + text_h + 1), 0.34, (240, 240, 240))

        cv2.line(canvas, (0, height), (width, height), (45, 55, 70), 1, cv2.LINE_AA)
        title = "TUBITAK 2209-B | Akilli EV Sarj ve Park Yonetim Sistemi (V4)"
        draw_text(canvas, title, (20, height + 22), 0.44, (255, 255, 255))
        info_x = width - 20 - text_size(self.model_info, 0.40)[0]
        draw_text(canvas, self.model_info, (info_x, height + 22), 0.40, (150, 165, 180))

        top, bottom, baseline = height + 34, height + 54, height + 48
        x = 20
        for name, count, color in (
            ("Bos", counts["station_bosta"], (110, 175, 30)),
            ("Sarjda", counts["station_sarj"], (220, 150, 20)),
            ("Ihlal", counts["station_park"], (20, 90, 220)),
            ("Fis Yerde", counts["Fis_yerde"], (50, 50, 220) if counts["Fis_yerde"] else (120, 130, 140)),
        ):
            text = f"{name}: {count}"
            right = x + text_size(text, 0.38)[0] + 22
            cv2.rectangle(canvas, (x, top), (right, bottom), (32, 38, 48), -1)
            cv2.rectangle(canvas, (x, top), (right, bottom), (55, 65, 80), 1)
            cv2.circle(canvas, (x + 8, height + 44), 3, color, -1, cv2.LINE_AA)
            draw_text(canvas, text, (x + 16, baseline), 0.38, (230, 230, 230))
            x = right + 8

        if alerts:
            text = f"! UYARI: {alerts[0]}"
            right = width - 20
            x = right - text_size(text, 0.38)[0] - 16
            cv2.rectangle(canvas, (x, top), (right, bottom), (25, 20, 120), -1)
            cv2.rectangle(canvas, (x, top), (right, bottom), (50, 50, 220), 1)
            draw_text(canvas, text, (x + 8, baseline), 0.38, (240, 240, 255))
        return canvas

    def process_image(self, source, save_path=None, show=True):
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError(f"Cannot read image: {source}")
        result = self.process_frame(frame)
        print(f"Inference: {result['performance']['inference_ms']:.1f} ms")
        if save_path:
            cv2.imwrite(str(save_path), result["annotated_frame"])
        if show:
            show_frame(result["annotated_frame"], delay=0)
            cv2.destroyAllWindows()

    def process_video(self, source, save_path=None, show=True, wait_limit=300, log_path=None):
        """Process a video file or webcam index until it ends or q/Esc is pressed."""
        live = str(source).isdigit()
        cap = cv2.VideoCapture(int(source) if live else str(source))
        if not cap.isOpened():
            raise ValueError(f"Cannot open source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        monitor = StationMonitor(wait_limit)
        started = time.monotonic()
        writer = None
        frames = inference_ms = total_ms = now = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                now = time.monotonic() - started if live else frames / fps
                result = self.process_frame(frame, monitor, now)
                annotated = result["annotated_frame"]
                frames += 1
                inference_ms += result["performance"]["inference_ms"]
                total_ms += result["performance"]["total_ms"]

                if save_path:
                    if writer is None:
                        # OpenCV silently drops frames of any other size, so use the annotated frame's own size
                        height, width = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    writer.write(annotated)
                if show and show_frame(annotated, delay=1) in (ord("q"), 27):
                    break
        except KeyboardInterrupt:
            print("Stopped by user")
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        if frames:
            print(f"{frames} frames | inference {inference_ms / frames:.1f} ms | {1000 * frames / total_ms:.1f} FPS")
            print("\n".join(monitor.summary(now)))
        if log_path:
            with open(log_path, "w", encoding="utf-8", newline="") as file:
                log = csv.writer(file)
                log.writerow(["time_s", "station", "from", "to", "duration_s"])
                log.writerows([f"{start:.1f}", *event, f"{duration:.1f}"] for start, *event, duration in monitor.events)


def main():
    parser = argparse.ArgumentParser(description="Smart parking and safety monitoring for EV charging stations")
    parser.add_argument("--source", required=True, help="image path, video path or webcam index")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.45, help="minimum confidence")
    parser.add_argument("--save", help="output path (.jpg or .mp4)")
    parser.add_argument("--wait-limit", type=float, default=5, help="minutes a car may block a station (video only)")
    parser.add_argument("--log", help="write every station state change to this .csv file (video only)")
    parser.add_argument("--no-show", action="store_true", help="do not open a preview window")
    args = parser.parse_args()
    if not Path(args.model).exists():
        parser.error(f"model not found: {args.model}")

    pipeline = EVChargingPipeline(args.model, args.conf)
    if Path(args.source).suffix.lower() in IMAGE_SUFFIXES:
        pipeline.process_image(args.source, args.save, not args.no_show)
    else:
        pipeline.process_video(args.source, args.save, not args.no_show, args.wait_limit * 60, args.log)


if __name__ == "__main__":
    main()
