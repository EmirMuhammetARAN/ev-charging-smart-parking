# User Guide

How to run the prototype and read its output. Installation and training are described in the [README](../README.md).

## Before you start

- The program needs trained weights. By default it looks for `runs/ev_charging_v4/weights/best.pt`; use `--model` to choose another file.
- The camera must not move. The program recognizes a charger by its place in the picture.
- Every charger should be fully visible, and the space between car and charger too, because the plug is what separates a charging car from a parked one.
- The models were trained on one simulated station. Check the detections on your own camera before you rely on any alert.

## Web interface

```bash
python app/demo.py
```

Open http://127.0.0.1:7860 in a browser on the same computer.

| Tab | Use |
| --- | --- |
| Gorsel Analizi | Upload a picture and press "Analiz Et". Shows the detections, the station counters and the alerts |
| Video / CCTV Analizi | Upload an .mp4 file and press "Videoyu Isle". Returns the video with detections and station timers |
| Proje ve Model Bilgileri | Model details and class list |

"Guven Esigi" is the minimum confidence. Raise it when you see false detections, lower it when objects are missed.

## Command line

```bash
python app/pipeline_v4.py --source image.jpg --save output.jpg
python app/pipeline_v4.py --source video.mp4 --save output.mp4 --wait-limit 10 --log events.csv
python app/pipeline_v4.py --source 0
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--source` | Image, video, or webcam number | required |
| `--model` | Weights file | YOLOv8m |
| `--conf` | Minimum confidence | 0.45 |
| `--save` | Save the annotated image or video | off |
| `--wait-limit` | Minutes a car may block a station before the alert, video only | 5 |
| `--log` | Save every station state change to a CSV file, video only | off |
| `--no-show` | Do not open a window | off |

Press `q` or `Esc` to stop a video.

## Reading the picture

| Label | Meaning |
| --- | --- |
| Bos Slot | Free station |
| Aktif Slot | Station that is charging a car |
| Ihlal Slot | Station blocked by a car that is not charging |
| Sarj Olan / Park Eden | Car that is charging / parked without charging |
| Fis Bosta / Fis Takili | Plug on its holder / connected to a car |
| FIS YERDE! | Plug on the ground |
| Hareketli | The car is moving |

On video, `#3 Aktif Slot 91% 12:40` means that station 3 has been charging a car for 12 minutes and 40 seconds. A new state counts only after it has lasted two seconds, so a single wrong frame does not reset the timer.

## Alerts

| Alert | Meaning |
| --- | --- |
| Guvenlik: 1 kablo yerde! | A plug lies on the ground |
| Istasyon 3: sarj bitti, 12:00 bekliyor | The plug was removed 12 minutes ago and the car is still there |
| Istasyon 3: 12:00 bekliyor | A car has blocked the station for 12 minutes without charging |
| Park Ihlali: 1 arac bekliyor | A car is at a station without charging, no matter for how long |

The status bar shows only the first alert, in this order. The web interface lists all alerts for a picture.

## Event log

`--log` writes one row for each change:

```
time_s,station,from,to,duration_s
1800.0,3,charging,blocked,1500.0
```

Here station 3 stopped charging 1800 seconds after the start of the video, after charging for 1500 seconds. The states are `free`, `charging` and `blocked`. The state in which a station ends the video is not in the log; it is included in the summary printed at the end.

## Known limits

- A plug that stays in the car after a full charge still counts as charging. The camera cannot see that the battery is full; that needs data from the charger.
- If the camera moves, chargers get new numbers and their timers restart.
- The program shows alerts on the screen only. It does not send messages.
