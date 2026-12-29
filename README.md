# YOLO projects

Eight small web apps built on YOLO, a fast family of models that find objects in pictures. Each app solves one job, has one plain page, and runs on your own computer.

| Project | What it does |
|---|---|
| [yolo-version-comparison](yolo-version-comparison) | Runs one photo through seven YOLO versions and shows boxes, time, size and object count side by side |
| [vehicle-counter](vehicle-counter) | Tracks vehicles in a road video and counts how many cross a line you draw, in and out |
| [exercise-counter](exercise-counter) | Counts squats, push-ups and bicep curls from the angle of the knee or elbow |
| [find-by-text](find-by-text) | Finds whatever you type in a photo, such as "red bag" or "helmet", without training |
| [annotation-converter](annotation-converter) | Converts training labels between YOLO, Pascal VOC and COCO, and reports the bad ones |
| [zone-monitor](zone-monitor) | Times how long each person stays in an area you mark, and paints a heat picture |
| [privacy-blur](privacy-blur) | Hides people, vehicles or screens in a photo before you share it |
| [safety-gear-check](safety-gear-check) | Checks a work site photo for people without a helmet or a safety vest |

## Run a project

You need Python 3.10 or newer. A GPU is not needed, but it makes the video apps much faster.

```
git clone https://github.com/adi3003/yolo-projects.git
cd yolo-projects
pip install -r requirements.txt
cd vehicle-counter
python main.py
```

Your browser opens by itself. Every project has samples, so you can try it at once. The first run downloads the model weights and needs internet: 5 to 20 MB for most apps, about 35 MB for the version comparison (seven models), and about 285 MB for `find-by-text` and `safety-gear-check`, because they also need a text model. After that the weights are kept in the `models` folder of the project.

`annotation-converter` uses no model. To run only that one, the light packages are enough: `pip install -r requirements-test.txt`.

Every app accepts `--port 9000` to use another port and `--no-browser` to not open the browser.

## Results on real data

Measured on 29 December 2026 on a free Kaggle GPU (Tesla T4):

| Project | Result |
|---|---|
| yolo-version-comparison | YOLO26n is best with mAP50-95 0.442, YOLOv8n is fastest with 7.2 ms |
| vehicle-counter | 6 of 6 videos counted correctly |
| exercise-counter | 9 of 9 videos counted correctly |
| find-by-text | precision 0.62 and recall 0.67 at the default score |
| annotation-converter | 929 of 929 boxes kept, largest change 0.385% of the image |
| zone-monitor | 5 of 5 videos and areas correct |
| privacy-blur | 95.5% of large, 74.7% of medium and 31.7% of small people hidden |
| safety-gear-check | right about helmets for 84.2% of the people and about vests for 63.7% |

The video tests are 2, 3 and 1 short videos that are also mirrored and played backwards. They show that the counting works, not how good it is on every camera.

Run it yourself in a free Kaggle notebook (GPU T4, internet on):

```
python kaggle/run_on_kaggle.py
```

It runs all tests, starts every app, sends it public data with known answers, and saves the numbers, the logs and a screenshot of every page in `kaggle_output/`. No login or key is needed. To run one project, add `--only vehicle-counter`.

| Project | How accuracy is measured |
|---|---|
| yolo-version-comparison | mAP on 500 labelled COCO val2017 images; precision and recall through the app on 100 of them |
| vehicle-counter | 6 videos where the crossings were counted by eye |
| exercise-counter | 9 videos where the reps were counted by eye |
| find-by-text | 200 COCO images: how many labelled objects are found, and how often it "finds" things that are not there |
| annotation-converter | COCO128 converted to another format and back: every box must return to the same place |
| zone-monitor | 5 videos where the visits were counted by eye |
| privacy-blur | 200 COCO images with people: the share of people that are hidden, by size |
| safety-gear-check | 200 labelled images of Construction-PPE |

## How the code is built

- Each project is one `main.py` (FastAPI) and one HTML page. There is no build step and no framework in the browser.
- **The model step is one small function.** Counting, geometry and conversion are plain functions that never touch the model, so the tests can check them with exact answers.
- Short helpers such as `read_upload` and `video_info` are repeated in each project on purpose, so every folder can be read and copied by itself.
- Uploads are limited to 15 MB, checked by their content and not by their name, and stay on your computer. Result videos are written to a temporary folder that is deleted when the app stops.

## Tests

```
pip install -r requirements-test.txt
python run_tests.py
```

These tests take well under a minute and download nothing: a stand-in takes the place of the model. To include the tests with the real models, install `requirements.txt` and set `RUN_MODEL_TESTS=1`.

## Good to know

- The models here are the two smallest sizes of their family, so they also run without a GPU. They miss small and far objects. The model is named at the top of each `main.py`. A larger one, such as `yolo26m.pt`, finds more and is slower.
- The Ultralytics library collects anonymous usage statistics by default. To turn that off, run `yolo settings sync=False` once.

## Licence

[AGPL-3.0](LICENSE), because the apps use the [Ultralytics](https://github.com/ultralytics/ultralytics) library and models, which have this licence. If you put a changed version online for others to use, you must share its source code too.

The sample files have their own licences. Each project README names the source.
