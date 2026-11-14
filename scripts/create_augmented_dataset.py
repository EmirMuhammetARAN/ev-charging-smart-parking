import os
import shutil
import random
import numpy as np
import cv2
import albumentations as A
import yaml
from pathlib import Path

GLOBAL_SEED = 42
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def build_transforms():
    rain_transform = A.Compose([
        A.RandomRain(
            slant_range=(-10, 10),
            drop_length=20,
            drop_width=1,
            drop_color=(200, 200, 200),
            blur_value=3,
            brightness_coefficient=0.85,
            rain_type="torrential",
            p=1.0
        )
    ])
    
    fog_transform = A.Compose([
        A.RandomFog(
            fog_coef_range=(0.3, 0.6),
            alpha_coef=0.1,
            p=1.0
        ),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.15, -0.05),
            contrast_limit=(-0.25, -0.1),
            p=1.0
        )
    ])
    
    dusk_transform = A.Compose([
        A.RandomBrightnessContrast(
            brightness_limit=(-0.35, -0.25),
            contrast_limit=(-0.15, 0.05),
            p=1.0
        ),
        A.MotionBlur(blur_limit=(3, 7), p=0.4),
        A.GaussNoise(std_range=(0.02, 0.06), p=0.5)
    ])
    
    return {
        "rain": rain_transform,
        "fog": fog_transform,
        "dusk": dusk_transform
    }

def main():
    src_dir = PROJECT_ROOT / "datasets" / "dataset v3"
    dst_dir = PROJECT_ROOT / "datasets" / "dataset_v4_augmented"
    
    src_train_img = src_dir / "train" / "images"
    src_train_lbl = src_dir / "train" / "labels"
    src_val_img = src_dir / "valid" / "images"
    src_val_lbl = src_dir / "valid" / "labels"
    
    dst_train_img = dst_dir / "train" / "images"
    dst_train_lbl = dst_dir / "train" / "labels"
    dst_val_img = dst_dir / "valid" / "images"
    dst_val_lbl = dst_dir / "valid" / "labels"
    
    for d in [dst_train_img, dst_train_lbl, dst_val_img, dst_val_lbl]:
        d.mkdir(parents=True, exist_ok=True)
        
    print("[*] 4x Zenginlestirilmis Egitim Veri Kumesi Olusturuluyor...")
    transforms = build_transforms()
    
    train_images = sorted(list(src_train_img.glob("*.jpg")) + list(src_train_img.glob("*.png")))
    print(f"[*] Kaynak train resim sayisi: {len(train_images)}")
    
    for idx, img_path in enumerate(train_images, 1):
        stem = img_path.stem
        lbl_path = src_train_lbl / f"{stem}.txt"
        
        # 1. Orijinal gorseli ve etiketini kopyala
        shutil.copy2(str(img_path), str(dst_train_img / img_path.name))
        if lbl_path.exists():
            shutil.copy2(str(lbl_path), str(dst_train_lbl / f"{stem}.txt"))
        
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 2. Sentetik hava varyantlarini uret (Rain, Fog, Dusk)
        for var_name, t_pipeline in transforms.items():
            aug_rgb = t_pipeline(image=img_rgb)["image"]
            aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)
            
            aug_img_name = f"{stem}_{var_name}.jpg"
            cv2.imwrite(str(dst_train_img / aug_img_name), aug_bgr)
            
            # Etiket koordinatlari piksel degil normalize oldugu icin ayni etiket kullanilir
            if lbl_path.exists():
                shutil.copy2(str(lbl_path), str(dst_train_lbl / f"{stem}_{var_name}.txt"))
                
        if idx % 50 == 0 or idx == len(train_images):
            print(f"    -> {idx}/{len(train_images)} resim islendi...")
            
    # 3. Validasyon kumesini kopyala (temiz kume olarak kalmali)
    val_images = sorted(list(src_val_img.glob("*.jpg")) + list(src_val_img.glob("*.png")))
    for img_path in val_images:
        shutil.copy2(str(img_path), str(dst_val_img / img_path.name))
        lbl_path = src_val_lbl / f"{img_path.stem}.txt"
        if lbl_path.exists():
            shutil.copy2(str(lbl_path), str(dst_val_lbl / f"{img_path.stem}.txt"))
            
    # 4. data.yaml dosyasini olustur
    yaml_content = {
        "path": str(dst_dir.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "names": {
            0: "Fis_Bosta",
            1: "Fis_Takili",
            2: "Fis_yerde",
            3: "car_charging",
            4: "car_parked",
            5: "station_bosta",
            6: "station_park",
            7: "station_sarj"
        }
    }
    with open(dst_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)
        
    total_train = len(list(dst_train_img.glob("*.jpg")))
    total_val = len(list(dst_val_img.glob("*.jpg")))
    print(f"\n[+] Veri kumesi basariyla hazirlandi!")
    print(f"    Train resimleri: {total_train} adet (195 Temiz + 195 Yagmur + 195 Sis + 195 Gece)")
    print(f"    Val resimleri:   {total_val} adet (Temiz referans)")
    print(f"    YAML:            {dst_dir / 'data.yaml'}")

if __name__ == "__main__":
    main()
