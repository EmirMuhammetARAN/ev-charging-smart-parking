"""Gradio demo of the EV charging station pipeline.

    python app/demo.py [--model path/to/best.pt] [--share]
"""

import argparse
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from pipeline_v4 import DEFAULT_MODEL, EVChargingPipeline

CLASS_DESCRIPTIONS = {
    "Fis_Bosta": "Sarj unitesi uzerinde bosta duran fis",
    "Fis_Takili": "Araca takilmis sarj fisi",
    "Fis_yerde": "Yerde birakilmis kablo/fis (Kritik Is Guvenligi Anomalisi)",
    "car_charging": "Sarj alan aktif arac",
    "car_parked": "Sarj etmeden park etmis arac (Ihlal)",
    "station_bosta": "Kullanima hazir bos sarj yuvasi",
    "station_park": "Sarjsiz isgal edilen istasyon alani",
    "station_sarj": "Aktif sarj yapilan istasyon alani",
}

# Class name, caption and color of each counter in the status panel
COUNTERS = [
    ("station_sarj", "SARJ OLUYOR", "#10b981"),
    ("station_park", "PARK IHLALI", "#f97316"),
    ("station_bosta", "MUSAIT (BOS)", "#3b82f6"),
    ("Fis_yerde", "FIS YERDE", "#ef4444"),
]


def format_report(result):
    performance = result["performance"]
    lines = [
        "### Sistem Analiz Ozeti",
        f"- **Inference Suresi:** {performance['inference_ms']:.1f} ms | **Anlik FPS:** {performance['fps']:.1f}",
        f"- **Toplam Tespit Edilen Nesne:** {len(result['detections'])}",
        "",
    ]
    if result["detections"]:
        lines += ["| Nesne Kodu | Turkce Tanim | Guven Skoru |", "|---|---|---|"]
        lines += [
            f"| `{det['class_name']}` | {CLASS_DESCRIPTIONS[det['class_name']]} | %{det['confidence'] * 100:.1f} |"
            for det in result["detections"]
        ]
    else:
        lines.append("*Herhangi bir nesne tespit edilemedi.*")
    return "\n".join(lines)


def format_status(result):
    counters = "".join(
        f'<div style="background:#111827;padding:10px;border-radius:8px;text-align:center;border-bottom:3px solid {color}">'
        f'<div style="font-size:22px;font-weight:bold;color:{color}">{result["counts"][name]}</div>'
        f'<div style="font-size:11px;color:#9ca3af">{caption}</div></div>'
        for name, caption, color in COUNTERS
    )
    badges = [(f"UYARI: {alert}", "#ef4444") for alert in result["alerts"]]
    badges = "".join(
        f'<div style="background:{color};color:white;padding:10px 14px;border-radius:6px;font-weight:bold;margin-top:6px">'
        f"{text}</div>"
        for text, color in badges or [("Tum Durumlar Normal - Guvenlik Anomalisi Yok", "#10b981")]
    )
    return (
        '<div style="background:#1f2937;border:1px solid #374151;border-radius:10px;padding:16px">'
        '<h4 style="margin:0 0 12px;color:#60a5fa">TUBITAK 2209-B - Istasyon Durum Paneli</h4>'
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:10px;margin-bottom:12px">'
        f"{counters}</div>{badges}</div>"
    )


def build_demo(pipeline):
    def analyze_image(image, confidence):
        if image is None:
            return None, "Lutfen bir gorsel yukleyin.", ""
        pipeline.confidence = confidence
        result = pipeline.process_frame(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        annotated = cv2.cvtColor(result["annotated_frame"], cv2.COLOR_BGR2RGB)
        return annotated, format_report(result), format_status(result)

    def analyze_video(video, confidence):
        if not video:
            return None
        pipeline.confidence = confidence
        output = Path(tempfile.mkdtemp()) / "annotated.mp4"
        pipeline.process_video(video, save_path=output, show=False)
        return str(output)

    with gr.Blocks(title="EV Sarj Istasyonu Akilli Yonetimi (V4)") as demo:
        gr.Markdown(
            "# EV Sarj Istasyonlarinda Yapay Zeka Tabanli Akilli Park Yonetimi ve Guvenlik Izleme Sistemi (V4)\n"
            "### TUBITAK 2209-B Projesi | Gazi Universitesi & Token Finansal Teknolojiler A.S."
        )
        # Both tabs share one model, so they also share one queue
        with gr.Tab("Gorsel Analizi"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(label="Gorsel Yukle", type="numpy", height=400)
                    image_confidence = gr.Slider(0.1, 0.95, value=0.5, step=0.05, label="Guven Esigi")
                    image_button = gr.Button("Analiz Et", variant="primary")
                with gr.Column():
                    image_output = gr.Image(label="Tespit Sonucu", type="numpy", height=400)
                    status = gr.HTML()
            report = gr.Markdown()
            image_button.click(
                analyze_image,
                [image_input, image_confidence],
                [image_output, report, status],
                concurrency_id="model",
            )

        with gr.Tab("Video / CCTV Analizi"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(label="Video Yukle (.mp4)")
                    video_confidence = gr.Slider(0.1, 0.95, value=0.5, step=0.05, label="Guven Esigi")
                    video_button = gr.Button("Videoyu Isle", variant="primary")
                with gr.Column():
                    video_output = gr.Video(label="Islenmis Video")
            video_button.click(analyze_video, [video_input, video_confidence], video_output, concurrency_id="model")

        with gr.Tab("Proje ve Model Bilgileri"):
            gr.Markdown(
                "### Varsayilan Model\n"
                "- YOLOv8m, 1024x1024, 100 epoch\n"
                "- Sentetik dogrulama (48 gorsel): mAP50 %96.9 | Precision %94.5 | Recall %94.8\n"
                "- Yalnizca sentetik veriyle egitildi, gercek kamera goruntusunde dogrulanmadi\n\n"
                "### Siniflar\n"
                + "\n".join(f"- `{name}`: {text}" for name, text in CLASS_DESCRIPTIONS.items())
            )
    return demo


def main():
    parser = argparse.ArgumentParser(description="Web demo of the EV charging station pipeline")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO weights (.pt)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()
    if not Path(args.model).exists():
        parser.error(f"model not found: {args.model}")

    demo = build_demo(EVChargingPipeline(args.model))
    demo.launch(server_name="127.0.0.1", server_port=7860, share=args.share, theme=gr.themes.Soft(), show_error=True)


if __name__ == "__main__":
    main()
