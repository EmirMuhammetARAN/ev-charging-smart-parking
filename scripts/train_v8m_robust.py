import os
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    yaml_file = PROJECT_ROOT / "datasets" / "dataset_v4_augmented" / "data.yaml"
    print("[*] YOLOv8m-Robust (Hava Kosuluna Dayanikli) GPU Egitimi Baslatiliyor...")
    print(f"[*] Veri seti: {yaml_file} (780 train, 48 val)")
    print("[*] Parametreler: 100 epoch, imgsz=1024, batch=8, device='0', workers=8")
    
    model_weight = PROJECT_ROOT / "yolov8m.pt"
    model = YOLO(str(model_weight))
    
    results = model.train(
        data=str(yaml_file),
        epochs=100,
        imgsz=1024,
        batch=8,
        name="ev_charging_v8m_robust",
        project=str((PROJECT_ROOT / "runs").resolve()),
        exist_ok=True,
        device="0",
        workers=8,
        verbose=True
    )
    print("[+] YOLOv8m-Robust egitimi basariyla tamamlandi!")

if __name__ == "__main__":
    main()
