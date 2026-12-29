"""Test every project on real public data in a Kaggle notebook. Needs internet and a T4 GPU, but no key.

    python kaggle/run_on_kaggle.py                          everything
    python kaggle/run_on_kaggle.py --only zone-monitor      one project (can be used more than once)
    python kaggle/run_on_kaggle.py --skip-install           the packages are already installed

Order: install the packages, run the light tests, run the tests with the real models, then start each app,
take a screenshot of its page, call it over HTTP and compare the answers with known labels.
Everything is saved in kaggle_output/: kaggle_results.json, the test output, screenshots and marked videos.

Real data: COCO val2017 (labels CC BY 4.0), COCO128, Ultralytics Construction-PPE (CC BY 4.0),
           Intel sample videos (CC BY 4.0) and CDC exercise videos (US public domain).
"""
import argparse
import base64
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if not os.access(ROOT, os.W_OK):     # Kaggle datasets are read-only, and the apps save weights next to main.py
    copy = Path("/kaggle/working") / ROOT.name
    shutil.copytree(ROOT, copy, dirs_exist_ok=True)      # copy again each time, so new code is used
    ROOT = copy
OUTPUT = ROOT / "kaggle_output"
DATA = Path(tempfile.gettempdir()) / "yolo-projects-data"   # kept between runs, not part of the output
PORTS = {
    "yolo-version-comparison": 8201, "vehicle-counter": 8202, "exercise-counter": 8203, "find-by-text": 8204,
    "annotation-converter": 8205, "zone-monitor": 8206, "privacy-blur": 8207, "safety-gear-check": 8208,
}
# What to click for the screenshot of each page.
CLICKS = {
    "yolo-version-comparison": ["#sample-1"], "vehicle-counter": ["#sample", "#count"], "exercise-counter": ["text=Try squat sample"],
    "find-by-text": ["#sample-1"], "annotation-converter": ["#sample-1"], "zone-monitor": ["#sample", "#watch"],
    "privacy-blur": ["#sample-1"], "safety-gear-check": ["#sample"],
}
RELEASE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
INTEL = "https://github.com/intel-iot-devkit/sample-videos/raw/master/"
MAP_IMAGES = 500                     # images for the standard accuracy score (mAP)
API_IMAGES = 200                     # images sent through the apps
COMPARE_IMAGES = 100                 # fewer here, because each image runs 7 models 3 times
LAST_START_MINUTES = 40              # no new project starts after this, so the whole run stays under an hour
results = {}


# ---------- Small helpers ----------

def shell(command: str):
    print("$", command, flush=True)
    subprocess.run(command, shell=True, check=True, stdout=subprocess.DEVNULL)


def fetch(url: str, path: Path) -> Path:
    """Download a file once. Tries again if the network fails."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as reply, open(f"{path}.part", "wb") as file:
                shutil.copyfileobj(reply, file)
                if reply.length:         # bytes that were promised but did not arrive
                    raise OSError(f"{url} stopped before the end")
            os.replace(f"{path}.part", path)
            return path
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 * attempt + 1)


def call(project: str, path: str, name: str, data: bytes, **form) -> dict:
    import httpx

    reply = httpx.post(f"http://127.0.0.1:{PORTS[project]}{path}", files={"file": (name, data)}, data=form, timeout=600)
    if reply.status_code != 200:
        raise RuntimeError(f"{reply.status_code}: {reply.text[:200]}")
    return reply.json()


def save_from_app(project: str, url: str, name: str):
    """Keep a file that an app made, such as a marked video."""
    import httpx

    (OUTPUT / name).write_bytes(httpx.get(f"http://127.0.0.1:{PORTS[project]}{url}", timeout=60).content)


@contextmanager
def running(project: str, **env):
    """Start one app, wait until it answers, and stop it at the end."""
    import httpx

    server = subprocess.Popen([sys.executable, "main.py", "--no-browser"], cwd=ROOT / project, env={**os.environ, **env})
    try:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError(f"{project} stopped while starting. Its error is printed above.")
            try:
                httpx.get(f"http://127.0.0.1:{PORTS[project]}/api/health", timeout=2).raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(1)
        else:
            raise RuntimeError(f"{project} did not answer within a minute")
        yield
    finally:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()


def iou(a, b) -> float:
    """How much two boxes overlap, from 0 to 1."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def match(found: list[dict], truth: list[dict]) -> list[tuple[int, int]]:
    """Pair each found object with a labelled one: same class, overlap of at least 0.5, best score first."""
    pairs, used = [], set()
    for i in sorted(range(len(found)), key=lambda i: -found[i]["score"]):
        options = [(iou(found[i]["box"], item["box"]), j) for j, item in enumerate(truth) if j not in used and item["label"] == found[i]["label"]]
        overlap, j = max(options, default=(0, None))
        if overlap >= 0.5:
            used.add(j)
            pairs.append((i, j))
    return pairs


def scores(right: int, found: int, truth: int) -> dict:
    """Precision: share of found boxes that are right. Recall: share of labelled objects that were found."""
    precision, recall = right / max(found, 1), right / max(truth, 1)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3)}


def middle(values) -> float | None:
    return round(statistics.median(values), 1) if values else None


# ---------- Data ----------

def read_yolo_labels(label_file: Path, names: list[str], width: int, height: int) -> list[dict]:
    objects = []
    for line in label_file.read_text().splitlines():
        number, x, y, w, h = [float(value) for value in line.split()[:5]]
        box = [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]
        objects.append({"label": names[int(number)], "box": box})
    return objects


def coco_names() -> list[str]:
    import yaml
    from ultralytics.utils import ROOT as PACKAGE

    names = yaml.safe_load((PACKAGE / "cfg/datasets/coco128.yaml").read_text(encoding="utf-8"))["names"]
    return [names[i] for i in range(80)]


def get_coco() -> Path:
    """The first 500 labelled images of COCO val2017. None of the models were trained on them."""
    folder = DATA / "coco500"
    labels = zipfile.ZipFile(fetch(RELEASE + "coco2017labels.zip", DATA / "coco2017labels.zip"))
    names = sorted(name for name in labels.namelist() if "/labels/val2017/" in name and name.endswith(".txt"))[:MAP_IMAGES]
    (folder / "labels/val").mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / "labels/val" / Path(name).name).write_bytes(labels.read(name))
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda name: fetch(f"http://images.cocodataset.org/val2017/{Path(name).stem}.jpg", folder / f"images/val/{Path(name).stem}.jpg"), names))
    return folder


def coco_samples(count: int):
    """Yield (image bytes, labelled objects)."""
    from PIL import Image

    names, folder = coco_names(), get_coco()
    for image_file in sorted((folder / "images/val").glob("*.jpg"))[:count]:
        width, height = Image.open(image_file).size
        yield image_file.read_bytes(), read_yolo_labels(folder / f"labels/val/{image_file.stem}.txt", names, width, height)


def get_ppe() -> Path:
    """The 200 validation images of Construction-PPE."""
    folder = DATA / "ppe"
    finished = folder / "finished"
    if not finished.exists():
        with zipfile.ZipFile(fetch(RELEASE + "construction-ppe.zip", DATA / "construction-ppe.zip")) as archive:
            for name in archive.namelist():
                parts = Path(name).parts
                for kind in ("images", "labels"):
                    if not name.endswith("/") and kind in parts and "val" in parts:
                        target = folder / kind / Path(name).name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(name))
        finished.touch()
    return folder


def video_variants(source: Path) -> dict[str, bytes]:
    """The same video as it is, mirrored, and played backwards. This gives more cases with known answers."""
    import cv2

    video = cv2.VideoCapture(str(source))
    fps, frames = video.get(cv2.CAP_PROP_FPS), []
    while True:
        good, frame = video.read()
        if not good:
            break
        frames.append(frame)
    variants = {"original": source.read_bytes()}
    height, width = frames[0].shape[:2]
    for name, changed in (("mirrored", (cv2.flip(frame, 1) for frame in frames)), ("backwards", reversed(frames))):
        path = DATA / f"{source.stem}-{name}.webm"      # WebM keeps the files below the 15 MB limit of the apps
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height))
        for frame in changed:
            writer.write(frame)
        writer.release()
        variants[name] = path.read_bytes()
    return variants


# ---------- One check per project ----------

def check_version_comparison():
    project = "yolo-version-comparison"
    totals, times, sizes = {}, {}, {}
    truth_count = 0
    with running(project):
        take_screenshot(project)
        for data, truth in coco_samples(COMPARE_IMAGES):
            truth_count += len(truth)
            for item in call(project, "/api/compare", "photo.jpg", data)["results"]:
                total = totals.setdefault(item["name"], [0, 0])
                total[0] += len(match(item["objects"], truth))
                total[1] += item["count"]
                times.setdefault(item["name"], []).append(item["ms"])
                sizes[item["name"]] = item["size_mb"]
    cpu_times = {}
    with running(project, CUDA_VISIBLE_DEVICES=""):     # most visitors have no GPU
        for data, _ in coco_samples(10):
            for item in call(project, "/api/compare", "photo.jpg", data)["results"]:
                cpu_times.setdefault(item["name"], []).append(item["ms"])

    from ultralytics import YOLO

    folder = get_coco()
    config = folder / "data.yaml"
    config.write_text(json.dumps({"path": str(folder), "train": "images/val", "val": "images/val", "names": dict(enumerate(coco_names()))}))
    table = {}
    for weights in sorted((ROOT / project / "models").glob("*.pt")):
        name = next(name for name in totals if name.lower() == weights.stem)
        box = YOLO(str(weights)).val(data=str(config), plots=False, verbose=False, project=str(DATA / "runs")).box
        table[name] = {
            "mAP50-95": round(float(box.map), 3), "mAP50": round(float(box.map50), 3), **scores(*totals[name], truth_count),
            "gpu_ms": middle(times[name]), "cpu_ms": middle(cpu_times[name]), "file_mb": sizes[name],
        }
    results[project] = {"map_images": MAP_IMAGES, "app_images": COMPARE_IMAGES, "labelled_objects_in_app_images": truth_count, "models": {name: table[name] for name in totals}}


def check_vehicle_counter():
    project = "vehicle-counter"
    second = fetch(INTEL + "person-bicycle-car-detection.mp4", DATA / "person-bicycle-car-detection.mp4")
    # Counted by eye. Backwards swaps in and out.
    cases = {
        "cars": (ROOT / project / "samples/cars.webm", 0.5, {"original": (2, 2), "mirrored": (2, 2), "backwards": (2, 2)}),
        "person-bicycle-car": (second, 0.65, {"original": (0, 2), "mirrored": (0, 2), "backwards": (2, 0)}),
    }
    rows = []
    with running(project):
        take_screenshot(project)
        for name, (path, height, answers) in cases.items():
            for variant, data in video_variants(path).items():
                reply = call(project, "/api/count", "video.mp4", data, x1=0, y1=height, x2=1, y2=height)
                rows.append({"video": name, "variant": variant, "expected": answers[variant], "counted": (reply["in"], reply["out"]), "right": answers[variant] == (reply["in"], reply["out"]), "types": reply["by_type"], "video_seconds": reply["video_seconds"], "seconds": reply["seconds"]})
                if variant == "original":
                    save_from_app(project, reply["video_url"], f"{project}-{name}.webm")
    results[project] = {"right": f"{sum(row['right'] for row in rows)} of {len(rows)}", "rows": rows}


def check_exercise_counter():
    project = "exercise-counter"
    rows = []
    with running(project):
        take_screenshot(project)
        for exercise, reps in {"squat": 2, "push-up": 3, "bicep-curl": 2}.items():      # counted by eye
            for variant, data in video_variants(ROOT / project / f"samples/{exercise}.webm").items():
                reply = call(project, "/api/count", "video.webm", data, exercise=exercise)
                rows.append({"exercise": exercise, "variant": variant, "expected": reps, "counted": reply["reps"], "right": reps == reply["reps"], "lowest_angles": [rep["lowest_angle"] for rep in reply["rep_list"]], "angle_range": (min(reply["angles"]), max(reply["angles"])), "seen_percent": reply["seen_percent"], "seconds": reply["seconds"]})
                if variant == "original":
                    save_from_app(project, reply["video_url"], f"{project}-{exercise}.webm")
    results[project] = {"right": f"{sum(row['right'] for row in rows)} of {len(rows)}", "rows": rows}


def check_find_by_text():
    project = "find-by-text"
    names = coco_names()
    levels = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
    right, found_count, absent = ({level: 0 for level in levels} for _ in range(3))
    truth_count = 0
    times = []
    with running(project):
        take_screenshot(project)
        for number, (data, truth) in enumerate(coco_samples(API_IMAGES)):
            present = sorted({item["label"] for item in truth})[:6]
            missing = [names[(number * 7 + k * 31) % 80] for k in range(5)]              # things that are not in the photo
            missing = [name for name in missing if name not in {item["label"] for item in truth}][:2]
            reply = call(project, "/api/find", "photo.jpg", data, text=",".join(present + missing), confidence=0.05)
            times.append(reply["ms"])
            truth = [item for item in truth if item["label"] in present]
            truth_count += len(truth)
            for level in levels:
                found = [item for item in reply["objects"] if item["score"] >= level]
                right[level] += len(match(found, truth))
                found_count[level] += len(found)
                absent[level] += sum(item["label"] in missing for item in found)
    results[project] = {
        "images": API_IMAGES, "labelled_objects": truth_count, "median_ms": middle(times),
        "by_lowest_score": {str(level): {**scores(right[level], found_count[level], truth_count), "boxes_for_things_not_there": absent[level]} for level in levels},
    }


def check_annotation_converter():
    project = "annotation-converter"
    data = fetch(RELEASE + "coco128.zip", DATA / "coco128.zip").read_bytes()
    convert = lambda content, target: call(project, "/api/convert", "labels.zip", content, target=target)

    def label_lines(content: bytes) -> dict:
        archive = zipfile.ZipFile(io.BytesIO(content))
        return {name: archive.read(name).decode().splitlines() for name in archive.namelist() if name.startswith("labels/")}

    rows = []
    with running(project):
        take_screenshot(project)
        first = convert(data, "yolo")
        before = label_lines(base64.b64decode(first["zip_base64"]))
        # The made-up class names sort as text in VOC, so compare boxes and not class numbers there.
        for path in (["coco"], ["voc"], ["coco", "voc"]):
            started = time.perf_counter()
            content = data
            for target in [*path, "yolo"]:
                content = base64.b64decode(convert(content, target)["zip_base64"])
            seconds = time.perf_counter() - started
            after = label_lines(content)
            moved = [abs(float(a) - float(b)) for name in before for old, new in zip(before[name], after[name], strict=True) for a, b in zip(old.split()[1:], new.split()[1:])]
            rows.append({"path": " > ".join(["yolo", *path, "yolo"]), "boxes": sum(map(len, after.values())), "largest_change_percent_of_image": round(100 * max(moved), 3), "seconds": round(seconds, 2)})
    results[project] = {"dataset": "COCO128", "images": first["images"], "boxes": first["boxes"], "problems": first["problems"], "rows": rows}


def check_zone_monitor():
    project = "zone-monitor"
    sample = ROOT / project / "samples/people.webm"
    floor, left, right = "0,45 100,45 100,100 0,100", "0,45 35,45 35,100 0,100", "65,45 100,45 100,100 65,100"
    # Counted by eye: (visits, most people at once). None means that number was not counted.
    cases = [("original", "floor", floor, (7, 3)), ("original", "left side", left, (4, None)), ("mirrored", "floor", floor, (7, 3)), ("mirrored", "right side", right, (4, None)), ("backwards", "floor", floor, (7, 3))]
    variants = video_variants(sample)
    rows = []
    with running(project):
        take_screenshot(project)
        for variant, place, zone, (visits, peak) in cases:
            reply = call(project, "/api/watch", "video.mp4", variants[variant], zone=zone)
            good = reply["count"] == visits and peak in (None, reply["peak"])
            rows.append({"variant": variant, "area": place, "expected": (visits, peak), "counted": (reply["count"], reply["peak"]), "right": good, "stays": [visit["seconds"] for visit in reply["visits"]], "seconds": reply["seconds"]})
            if len(rows) == 1:
                save_from_app(project, reply["video_url"], f"{project}.webm")
                save_from_app(project, reply["heat_url"], f"{project}-heat.jpg")
    results[project] = {"right": f"{sum(row['right'] for row in rows)} of {len(rows)}", "rows": rows}


def check_privacy_blur():
    project = "privacy-blur"
    found_count = right = truth_count = images = 0
    by_size = {"small (under 32 px)": [0, 0], "medium (32 to 96 px)": [0, 0], "large (over 96 px)": [0, 0]}
    times = []
    with running(project):
        take_screenshot(project)
        for data, truth in coco_samples(MAP_IMAGES):
            people = [item for item in truth if item["label"] == "person"]
            if not people or images == API_IMAGES:
                continue
            images += 1
            started = time.perf_counter()
            reply = call(project, "/api/hide", "photo.jpg", data)
            times.append(1000 * (time.perf_counter() - started))
            pairs = match(reply["objects"], people)
            hidden = {j for _, j in pairs}
            right, found_count, truth_count = right + len(pairs), found_count + len(reply["objects"]), truth_count + len(people)
            for j, person in enumerate(people):
                x1, y1, x2, y2 = person["box"]
                side = ((x2 - x1) * (y2 - y1)) ** 0.5
                group = by_size[list(by_size)[(side >= 32) + (side >= 96)]]
                group[0] += j in hidden
                group[1] += 1
        for name in ("cyclists", "workers"):
            reply = call(project, "/api/hide", "photo.jpg", (ROOT / project / f"samples/{name}.jpg").read_bytes())
            (OUTPUT / f"{project}-{name}.jpg").write_bytes(base64.b64decode(reply["image_base64"]))
    results[project] = {
        "images_with_people": images, "labelled_people": truth_count, **scores(right, found_count, truth_count),
        "share_hidden_by_size": {name: {"people": total, "hidden": round(good / max(total, 1), 3)} for name, (good, total) in by_size.items()},
        "median_ms_for_the_whole_request": middle(times),
    }


def check_safety_gear():
    from PIL import Image

    project = "safety-gear-check"
    names = ["helmet", "gloves", "vest", "boots", "goggles", "person", "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
    folder = get_ppe()
    photos = []                          # (JPEG bytes, labelled objects)
    for path in sorted((folder / "images").iterdir()):
        label_file = folder / "labels" / f"{path.stem}.txt"
        if label_file.exists():
            image, picture = Image.open(path), io.BytesIO()
            image.convert("RGB").save(picture, "JPEG", quality=95)
            photos.append((picture.getvalue(), read_yolo_labels(label_file, names, *image.size)))
    table = {}

    def inside(item, person, top, bottom) -> bool:
        x, y = (item["box"][0] + item["box"][2]) / 2, (item["box"][1] + item["box"][3]) / 2
        x1, y1, x2, y2 = person["box"]
        return x1 <= x <= x2 and y1 + top * (y2 - y1) <= y <= y1 + bottom * (y2 - y1)

    with running(project):
        take_screenshot(project)
        for level in (0.1, 0.2, 0.3):
            # For each item: right "missing" warnings, all warnings, people who really miss it, right answers, people judged.
            counts = {"helmet": [0] * 5, "vest": [0] * 5}
            people_found = people_total = 0
            for data, truth in photos:
                reply = call(project, "/api/check", "photo.jpg", data, confidence=level)
                people = [item for item in truth if item["label"] == "person"]
                found = [{**person, "label": "person"} for person in reply["people"]]
                people_total += len(people)
                for i, j in match(found, people):
                    people_found += 1
                    for gear, (top, bottom) in {"helmet": (-0.05, 0.4), "vest": (0.05, 0.9)}.items():
                        has = any(item["label"] == gear and inside(item, people[j], top, bottom) for item in truth)
                        lacks = any(item["label"] == f"no_{gear}" and inside(item, people[j], top, bottom) for item in truth)
                        if has == lacks or found[i]["status"] == "too small to check":
                            continue             # the labels do not say, or two people overlap
                        warned = not found[i][gear]
                        total = counts[gear]
                        total[0] += warned and lacks
                        total[1] += warned
                        total[2] += lacks
                        total[3] += warned == lacks
                        total[4] += 1
            table[str(level)] = {"people_found": f"{people_found} of {people_total}", **{
                gear: {"people_judged": total[4], "right_answers": round(total[3] / max(total[4], 1), 3), "missing_warnings": scores(*total[:3])}
                for gear, total in counts.items()
            }}
    results[project] = {"dataset": "Construction-PPE validation", "images": len(photos), "by_lowest_score": table}


# ---------- Screenshots ----------

def take_screenshot(project: str):
    """Open the page like a visitor, run the first sample and save a picture. A failure here does not stop the check."""
    if arguments.skip_screenshots:
        return
    from playwright.sync_api import sync_playwright

    folder = OUTPUT / "screenshots"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as player:
            browser = player.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 860}, color_scheme="light")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{PORTS[project]}")
            for click in CLICKS[project]:
                page.click(click)
            page.wait_for_function("document.getElementById('status').textContent === 'Done.' || document.getElementById('status').classList.contains('error')", timeout=240000)
            page.wait_for_timeout(800)       # let the video load, then show a picture from its middle
            page.evaluate("document.querySelectorAll('video').forEach((video) => { if (Number.isFinite(video.duration)) video.currentTime = video.duration / 2; })")
            page.wait_for_timeout(1200)
            status = page.inner_text("#status")
            page.screenshot(path=folder / f"{project}.png", full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(400)
            fits = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            page.screenshot(path=folder / f"{project}-phone.png", full_page=True)
            browser.close()
        results[f"{project}: page"] = {"status": status, "script_errors": errors, "fits_phone": fits}
    except Exception as error:
        results[f"{project}: page"] = f"ERROR {type(error).__name__}: {error}"[:400]


# ---------- Run everything ----------

CHECKS = {
    "yolo-version-comparison": check_version_comparison, "vehicle-counter": check_vehicle_counter, "exercise-counter": check_exercise_counter,
    "find-by-text": check_find_by_text, "annotation-converter": check_annotation_converter, "zone-monitor": check_zone_monitor,
    "privacy-blur": check_privacy_blur, "safety-gear-check": check_safety_gear,
}


def machine() -> dict:
    try:
        import torch
        import ultralytics

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        return {"gpu": gpu, "cpu_cores": os.cpu_count(), "python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__}
    except ImportError:
        return {"gpu": "PyTorch is not installed", "cpu_cores": os.cpu_count(), "python": sys.version.split()[0]}


def run_tests(name: str, projects: list[str], **env):
    """Run the tests, keep the full output in a file and print the end of it."""
    if not projects:
        return
    done = subprocess.run(
        [sys.executable, str(ROOT / "run_tests.py"), *projects], env={**os.environ, **env},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    (OUTPUT / f"{name}.txt").write_text(done.stdout, encoding="utf-8")
    print(done.stdout[-7000:], flush=True)
    counts, project = {}, ""
    for line in done.stdout.splitlines():
        if line.startswith("=== "):      # run_tests.py prints the project name like this
            project = line.strip("= ")
        elif re.match(r"\d+ (passed|failed|skipped|error)", line):
            counts[project] = line
    results[name] = {"result": "passed" if done.returncode == 0 else "FAILED", "projects": counts}


def save_results(started: float):
    results["total_minutes"] = round((time.time() - started) / 60, 1)
    (OUTPUT / "kaggle_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    started = time.time()
    chosen = arguments.only or list(CHECKS)
    for folder in (DATA, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    if not arguments.skip_install:
        shell(f'"{sys.executable}" -m pip install -q -r "{ROOT / "requirements.txt"}" "pytest>=8" "httpx>=0.27" playwright')
        if not arguments.skip_screenshots:
            try:
                shell(f'"{sys.executable}" -m playwright install --with-deps chromium')
            except subprocess.CalledProcessError as error:
                print("Chromium could not be installed, so there will be no screenshots:", error, flush=True)
                results["screenshots"] = "NOT TAKEN: Chromium could not be installed"
                arguments.skip_screenshots = True

    converter = ROOT / "annotation-converter"
    if converter.exists() and not list((converter / "samples").glob("*.zip")):   # Kaggle unpacks ZIP files inside a dataset
        shell(f'cd "{converter}" && "{sys.executable}" make_samples.py')

    with ThreadPoolExecutor(2) as background:           # download the data while the tests run
        if {"yolo-version-comparison", "find-by-text", "privacy-blur"} & set(chosen):
            background.submit(get_coco)
        if "safety-gear-check" in chosen:
            background.submit(get_ppe)
        print("\n##### 1. Light tests, no model", flush=True)
        run_tests("light_tests", chosen, RUN_MODEL_TESTS="0")
        if arguments.model_tests == "1":
            print("\n##### 2. Tests with the real models", flush=True)
            # annotation-converter uses no model, so it has no such tests.
            run_tests("model_tests", [name for name in chosen if name != "annotation-converter"], RUN_MODEL_TESTS="1", PYTEST_ADDOPTS="-m model")
    results["machine"] = machine()
    save_results(started)

    print("##### 3. Real data through each app", flush=True)
    for project in chosen:
        clock = time.time()
        if clock - started > LAST_START_MINUTES * 60:
            results[project] = f"NOT RUN: time limit. Run it alone: python kaggle/run_on_kaggle.py --skip-install --only {project}"
            continue
        try:
            CHECKS[project]()
        except Exception as error:
            traceback.print_exc()
            results[project] = f"ERROR {type(error).__name__}: {error}"
        print(f"{project} finished in {time.time() - clock:.0f} s", flush=True)
        save_results(started)            # after every project, so a stopped run still leaves its numbers

    save_results(started)
    print("\n##### 4. Results")
    for name, value in results.items():
        print(f"{name}: {json.dumps(value, ensure_ascii=False)}")
    folder = Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT
    print("Saved:", shutil.make_archive(str(folder / "yolo_output"), "zip", OUTPUT))
    print("ALL DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", choices=list(CHECKS), help="check only this project")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-screenshots", action="store_true")
    parser.add_argument("--model-tests", choices=["0", "1"], default="1", help="0 leaves out the tests that need a model")
    arguments = parser.parse_args()
    main()
