import cv2
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from scripts.pipeline_v4 import EVChargingPipelineV4

def main():
    img_path = PROJECT_ROOT / "datasets" / "rain_test" / "images" / "frame_0132_png.rf.wSIhwhfsMybgDvC5IibU.png"
    model_baz_path = PROJECT_ROOT / "runs" / "ev_charging_v4" / "weights" / "best.pt"
    model_rob_path = PROJECT_ROOT / "runs" / "ev_charging_v8m_robust" / "weights" / "best.pt"

    print("[*] Modeller yukleniyor...")
    p_baz = EVChargingPipelineV4(model_path=str(model_baz_path), confidence=0.45)
    p_rob = EVChargingPipelineV4(model_path=str(model_rob_path), confidence=0.45)

    frame = cv2.imread(str(img_path))
    if frame is None:
        raise FileNotFoundError(f"Gorsel bulunamadi: {img_path}")

    print("[*] Cikarimlar yapiliyor (conf=0.45)...")
    res_baz = p_baz.process_frame(frame.copy())
    res_rob = p_rob.process_frame(frame.copy())

    img_baz = res_baz["annotated_frame"]
    img_rob = res_rob["annotated_frame"]
    h, w = img_baz.shape[:2]

    # Ust baslik bandi ekleme
    banner_h = 44
    def add_banner(img, title, subtitle):
        out = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
        out[:banner_h, :] = (20, 24, 30)
        out[banner_h:, :] = img
        cv2.line(out, (0, banner_h - 1), (w, banner_h - 1), (50, 60, 75), 1)
        cv2.putText(out, title, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(out, subtitle, (w - sw - 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 180, 200), 1, cv2.LINE_AA)
        return out

    banner_baz = add_banner(img_baz, "(a) YOLOv8m-Baz", "Egitim: Yalnizca Temiz Veri (dataset v3)")
    banner_rob = add_banner(img_rob, "(b) YOLOv8m-Robust", "Egitim: 4x Cevre & Hava Verisi (v4-Augmented)")

    # Ince ayirici serit
    divider = np.zeros((h + banner_h, 6, 3), dtype=np.uint8) + 40

    side_by_side = np.hstack([banner_baz, divider, banner_rob])

    out1 = PROJECT_ROOT / "results" / "test_yagmur_sonuc.jpg"
    out2 = PROJECT_ROOT / "results" / "karsilastirma_yagmur_baz_vs_robust.jpg"

    cv2.imwrite(str(out1), side_by_side, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out2), side_by_side, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"[+] Karsilastirma gorseli hazirlandi: {out1} ({side_by_side.shape[1]}x{side_by_side.shape[0]})")

if __name__ == "__main__":
    main()
