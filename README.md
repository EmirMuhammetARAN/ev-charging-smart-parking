# EV Charging Station Smart Parking

A computer vision prototype that monitors an electric vehicle charging station. It detects cars, plugs and charging stations, shows which stations are free, charging or blocked, and raises an alert when a car blocks a station without charging or a plug is left on the ground. On video it also measures how long each station charges and how long a car stays there after charging.

Built as a TÜBİTAK 2209-B undergraduate research project. The detector is a COCO-pretrained YOLOv8 model, fine-tuned only on synthetic images rendered in NVIDIA Isaac Sim.

## Classes

| Class | Meaning |
| --- | --- |
| `Fis_Bosta` | Plug on its holder |
| `Fis_Takili` | Plug connected to a car |
| `Fis_yerde` | Plug on the ground (alert) |
| `car_charging` | Car that is charging |
| `car_parked` | Car that is parked without charging |
| `station_bosta` | Free station |
| `station_park` | Station blocked by a car that is not charging (alert) |
| `station_sarj` | Station that is charging a car |

## Results

Best checkpoint of each model on the 48 validation images at 1024x1024. The last three columns use the same images with synthetic heavy rain, fog and dusk.

| Model | Training images | mAP50 | mAP50-95 | Rain mAP50 | Fog mAP50 | Dusk mAP50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8m (default) | 195 clean | 96.9% | 83.1% | 81.1% | 7.2% | 72.6% |
| YOLOv8m Robust | 780 clean, rain, fog, dusk | 94.3% | 81.1% | 92.9% | 84.5% | 85.8% |
| YOLOv8n | 195 clean | 94.7% | 79.5% | 69.9% | 44.0% | 65.7% |
| YOLOv8n Robust | 780 clean, rain, fog, dusk | 94.4% | 79.5% | 92.3% | 83.0% | 84.6% |

On an RTX 4080 Laptop GPU, detection takes about 20 ms per 1024x1024 frame with YOLOv8m (51 FPS) and 11 ms with YOLOv8n (about 90 FPS), including pre- and post-processing. On the laptop's CPU it takes 668 ms and 121 ms. Edge devices such as a Jetson or a Raspberry Pi were not tested.

### Limitations

- All images, including the validation set, show one simulated station with one charger model from three nearly identical camera views. The scores tell how well the models know this scene, not how they would perform at a real station.
- The models are not ready for real stations. The default model reaches only 1.4% mAP50 on real photos (see below).
- Two of the 48 validation images are almost identical to training images.
- Training and evaluation rain come from the same image filter with different settings, so results in real rain may differ. The fog and dusk tests use the same settings as the training images of the Robust models, which favors those models.

## First test on real photos

We collected 150 openly licensed photos of real charging stations and split them by photographer: 104 for training and 46 for testing. YOLOv8n was trained from COCO weights with and without the real photos, using the same settings and number of steps. The table shows the mean of three seeds, measured on the 46 test photos at 640x640 with the last checkpoint. The models trained with real photos reach 39.8% at 384x384 and 42.8% at 1024x1024.

| Training images | mAP50 (range) | mAP50-95 |
| --- | ---: | ---: |
| Simulation only | 2.9% (2.5 to 3.3) | 1.2% |
| Simulation and 104 real photos | 45.4% (44.6 to 46.5) | 30.0% |

A few real photos help a lot, but the result is still too weak for real use: connected plugs reach only 8% and blocked stations 13%. On the simulated validation images, mAP50 drops from 94.2% to 92.2%.

These numbers are preliminary. An LLM made and reviewed the labels, and no person has checked them yet. The test set is small, with 13 connected plugs and 11 blocked stations, and it has no plug on the ground. The photos and these weights are not published.

## Repository layout

```
simulation/
  isaac_sim_auto_capture.py     Renders random parking scenes in Isaac Sim
  station_efficiency.py         Estimates how much wait alerts could improve station use
training/
  create_augmented_dataset.py   Adds a rain, a fog and a dusk copy of every training image
  create_weather_tests.py       Builds the rainy, foggy and dusky validation sets
  train.py                      Trains one of the four models
  evaluate_weather.py           Compares the models on clean and weather images
  create_comparison_figure.py   Draws the default and the robust model side by side
  finetune_real.py              Trains YOLOv8n on simulation images and real photos (experiment)
app/
  pipeline_v4.py                Detection, alerts and status bar for images, videos and webcams
  monitor.py                    Station timers and car movement for videos and webcams
  demo.py                       Web interface
docs/
  user_guide.md                 How to run the prototype and read its output
```

`datasets/`, `runs/` (trained weights), `results/` and the Isaac Sim scene file are not part of the repository.

## Setup

```bash
pip install -r requirements.txt
```

The video tab of the web demo also needs `ffmpeg` on the PATH, otherwise the browser cannot play the result.

The dataset has 243 labeled images (195 train, 48 validation), mostly in daylight with some night and fog scenes. You can browse it on [Roboflow Universe](https://universe.roboflow.com/emirs-workspace-nkuro/tubitak_ev_charging) (CC BY 4.0), but there is no ready-made download of the dataset or the trained weights yet. The commands below expect the dataset in YOLOv8 format in `datasets/dataset v3/`.

## Usage

Train the default model and run it. The pipeline and the demo use its weights unless you pass `--model`.

```bash
python training/train.py v8m

python app/pipeline_v4.py --source image.jpg --save output.jpg --no-show
python app/pipeline_v4.py --source video.mp4 --wait-limit 5 --log events.csv
python app/pipeline_v4.py --source 0    # webcam

python app/demo.py                      # http://127.0.0.1:7860
```

The [user guide](docs/user_guide.md) explains the options, labels and alerts.

The station timers need a fixed camera. The wait is counted from the moment the plug leaves the car: a plug that stays in after a full charge still looks like charging, and only data from the charger could tell the difference.

Train and compare all four models:

```bash
python training/create_augmented_dataset.py
python training/create_weather_tests.py

python training/train.py v8n
python training/train.py v8m_robust
python training/train.py v8n_robust

python training/evaluate_weather.py
```

Training needs an NVIDIA GPU. On an RTX 4080 Laptop GPU the runs took 17 (`v8m`), 14 (`v8n`), 104 (`v8m_robust`) and 44 minutes (`v8n_robust`). Continue an interrupted run with `--resume`.

To render new images, open your own station scene in Isaac Sim 5.1 and follow the instructions at the top of `simulation/isaac_sim_auto_capture.py`. The object paths and positions in the script belong to the original scene.

## Station efficiency estimate

`python simulation/station_efficiency.py` simulates random arrivals at stations with 2, 4 and 8 chargers. It assumes that cars block a charger for 20 to 35 minutes after charging, and that drivers leave when they would queue for more than 30 minutes. The table shows how many more cars a station serves when alerts remove part of the blocking time, as the mean and range over 9 station setups. Demand is relative to what the station can serve without alerts.

| Blocking time removed | Demand 70% | Demand 100% | Demand 130% |
| --- | ---: | ---: | ---: |
| 25% | 3% (1 to 6) | 6% (4 to 8) | 8% (5 to 12) |
| 50% | 5% (1 to 11) | 11% (8 to 16) | 17% (12 to 23) |
| 75% | 7% (1 to 15) | 16% (10 to 24) | 26% (20 to 33) |
| 100% | 8% (1 to 17) | 19% (10 to 30) | 33% (27 to 44) |

How drivers react to alerts was not measured, so these are what-if numbers, not results of the prototype.

## LLM use

An LLM helped refactor the code, wrote the station timers, the efficiency simulation and the real-photo training script, labeled the real photos, and helped write this README and the user guide.
