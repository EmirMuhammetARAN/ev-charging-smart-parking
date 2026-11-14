import argparse
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "YOLOv8m Baz": PROJECT_ROOT / "runs" / "ev_charging_v4" / "weights" / "best.pt",
    "YOLOv8m Robust": PROJECT_ROOT / "runs" / "ev_charging_v8m_robust" / "weights" / "best.pt",
    "YOLOv8n Baz": PROJECT_ROOT / "runs" / "ev_charging_v8n" / "weights" / "best.pt",
    "YOLOv8n Robust": PROJECT_ROOT / "runs" / "ev_charging_v8n_robust" / "weights" / "best.pt",
}

def parse_args():
    parser = argparse.ArgumentParser(description="EV Charging Smart Parking - Coklu Model Degerlendirme Protokolu")
    parser.add_argument("--protocol", choices=["benchmark", "operational"], default="benchmark",
                        help="benchmark (Ultralytics standart dogrulama: conf=0.001, NMS IoU=0.70) veya operational (Canli esik: conf=0.25, NMS IoU=0.60)")
    parser.add_argument("--device", default="0", help="CUDA device (0) veya cpu")
    return parser.parse_args()

def evaluate():
    args = parse_args()
    
    if args.protocol == "benchmark":
        conf, iou = 0.001, 0.70
        proto_name = "Ultralytics standart dogrulama ayarlari (conf=0.001, NMS IoU=0.70)"
    else:
        conf, iou = 0.25, 0.60
        proto_name = "Operasyonel Dagitim Protokolu (conf=0.25, NMS IoU=0.60)"

    rain_yaml = PROJECT_ROOT / "datasets" / "rain_test" / "data.yaml"
    clean_yaml = PROJECT_ROOT / "datasets" / "dataset v3" / "data.yaml"

    print("=" * 80)
    print(f"[*] DEGERLENDIRME BASLIYOR: {proto_name}")
    print("=" * 80)

    results = []

    for model_name, weight_path in MODELS.items():
        if not weight_path.exists():
            print(f"[-] Model bulunamadi, atlaniyor: {weight_path}")
            continue

        print(f"\n[*] Model test ediliyor: {model_name} ({weight_path.name})")
        model = YOLO(str(weight_path))

        # 1. Temiz Dogrulama
        m_clean = model.val(
            data=str(clean_yaml),
            imgsz=1024,
            batch=8,
            conf=conf,
            iou=iou,
            device=args.device,
            workers=0,
            verbose=False
        )

        # 2. Sentetik Yagmur Testi
        m_rain = model.val(
            data=str(rain_yaml),
            imgsz=1024,
            batch=8,
            conf=conf,
            iou=iou,
            device=args.device,
            workers=0,
            verbose=False
        )

        clean_map = m_clean.box.map50 * 100
        rain_map = m_rain.box.map50 * 100
        drop = clean_map - rain_map

        results.append({
            "name": model_name,
            "clean_map": clean_map,
            "rain_map": rain_map,
            "drop": drop
        })

    print("\n" + "=" * 80)
    print(f"                    SONUC TABLOSU: {proto_name}")
    print("=" * 80)
    print(f"{'Model':<18} | {'Temiz Dogrulama mAP50':<22} | {'Sentetik Yagmur mAP50':<22} | {'Dusus (YP)':<10}")
    print("-" * 80)
    for r in results:
        print(f"{r['name']:<18} | %{r['clean_map']:<21.2f} | %{r['rain_map']:<21.2f} | {r['drop']:<9.2f} YP")
    print("=" * 80)

if __name__ == "__main__":
    evaluate()
