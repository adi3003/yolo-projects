# YOLO version comparison

Is a newer YOLO always better? Choose a photo and see what seven versions find in it, side by side: YOLOv5nu, YOLOv8n, YOLOv9t, YOLOv10n, YOLO11n, YOLO12n and YOLO26n. These are the smallest models of each version.

![Screenshot](../docs/yolo-version-comparison.png)

For every version the page shows the photo with boxes, the number of objects, the time and the size of the weights.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8201 and press **Try bicycles sample**. The first run downloads about 5 MB per version.

## How it works

1. The photo is turned the right way up. Phones save the rotation as a note in the file, and without this step the boxes would be in the wrong place.
2. Each model runs once on a blank picture before it is timed. The first run of a model is always slow, so timing it would be unfair.
3. Each model then runs 3 times on the photo and the middle time is kept. One slow run, for example because another program was busy, does not change the result.
4. Only one photo is processed at a time, so two visitors cannot slow down each other's times.

**Time** is preparing the picture, running the model and cleaning up the boxes. **Size** is the weights file on disk.

## API

`POST /api/compare` with `file`, `models` (for example `yolov8n,yolo26n`; empty means all) and `confidence` (0.05 to 0.95).

## Results

Measured on a free Kaggle GPU (Tesla T4). mAP is from 500 COCO val2017 photos; F1 is from 100 of them, sent through the app.

| Model | mAP50-95 | mAP50 | F1 | GPU ms | CPU ms | File |
|---|---|---|---|---|---|---|
| YOLOv5nu | 0.369 | 0.523 | 0.588 | 8.0 | 54.8 | 5.6 MB |
| YOLOv8n | 0.404 | 0.553 | 0.633 | 7.2 | 57.6 | 6.5 MB |
| YOLOv9t | 0.413 | 0.555 | 0.599 | 16.3 | 78.8 | 5.0 MB |
| YOLOv10n | 0.431 | 0.582 | 0.626 | 8.4 | 53.7 | 5.9 MB |
| YOLO11n | 0.417 | 0.572 | 0.627 | 9.0 | 57.2 | 5.6 MB |
| YOLO12n | 0.439 | 0.596 | 0.627 | 13.7 | 73.5 | 5.6 MB |
| YOLO26n | 0.442 | 0.608 | 0.627 | 10.3 | 54.0 | 5.5 MB |

So a newer version is not always better at everything. YOLO26n has the best mAP, but YOLOv8n is the fastest on the GPU, and at the limit that the app uses it is as good as the others.

## Limits

- One photo does not tell you which model is better. That is what the mAP table is for: it uses hundreds of labelled photos.
- The object count is what the model found, not what is really there. More boxes can also mean more mistakes.
- Times depend on your computer. Compare them with each other, not with times from another machine.

## Samples

Both photos are CC0 (free to use), from Wikimedia Commons, made smaller:
`bicycles.jpg` is "Atop berm in 2015 Tour de SI jeh.jpg" by Jim.henderson; `desk.jpg` is "Laptop and coffee on a desk.jpg" by Lauren Mancke.
