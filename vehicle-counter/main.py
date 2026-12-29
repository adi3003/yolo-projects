"""Track vehicles in a short video and count how many cross a line, in and out."""
import argparse
import csv
import io
import math
import tempfile
import threading
import time
import uuid
import webbrowser
from collections import Counter
from contextlib import suppress
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"          # weights are downloaded here on first use
MODEL_NAME = "yolo26s.pt"
MAX_BYTES = 15 * 1024 * 1024
MAX_SECONDS = 60
TARGET_FPS = 15                      # 15 frames per second is enough to follow a car
MAX_OUTPUT_WIDTH = 960
VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}   # COCO class numbers

app = FastAPI(title="Vehicle counter")
results_dir = tempfile.TemporaryDirectory(prefix="vehicle-counter-", ignore_cleanup_errors=True)   # deleted when the app stops
loaded = {}
busy = threading.Lock()              # one video at a time
progress = {"done": 0, "total": 0}


# ---------- Counting logic (no model needed) ----------

def side_of_line(point, start, end, margin: float) -> int:
    """Return 1 for the 'in' side, -1 for the 'out' side, 0 when too close to the line to be sure.

    The cross product gives the distance to the line, with a sign that tells the side.
    Standing at the start and looking at the end, 'in' is the right-hand side.
    """
    (x, y), (x1, y1), (x2, y2) = point, start, end
    cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    distance = cross / math.dist(start, end)
    if abs(distance) <= margin:
        return 0
    return 1 if distance > 0 else -1


def paths_cross(a, b, c, d) -> bool:
    """True if the straight path a-b crosses the straight path c-d."""
    def turn(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return turn(a, b, c) * turn(a, b, d) <= 0 and turn(c, d, a) * turn(c, d, b) <= 0


class LineCounter:
    """Counts a vehicle when it moves from one side of the line to the other."""

    def __init__(self, start, end, margin: float):
        self.start, self.end, self.margin = start, end, margin
        self.last_seen = {}          # vehicle id -> (side, point) from the last time the side was clear
        self.events = []

    def update(self, vehicle_id: int, label: str, point, seconds: float):
        side = side_of_line(point, self.start, self.end, self.margin)
        if side == 0:
            return                   # on the line: wait, so a shaking box is not counted twice
        before = self.last_seen.get(vehicle_id)
        self.last_seen[vehicle_id] = (side, point)
        if before is None or before[0] == side:
            return
        if not paths_cross(before[1], point, self.start, self.end):
            return                   # it went around the end of the line
        self.events.append({
            "time_seconds": round(seconds, 2),
            "vehicle_id": vehicle_id,
            "type": label,
            "direction": "in" if side > 0 else "out",
        })

    def total(self, direction: str) -> int:
        return sum(event["direction"] == direction for event in self.events)


def count_by_type(events: list[dict]) -> list[dict]:
    """Totals for each vehicle type, for the table on the page."""
    totals = Counter((event["type"], event["direction"]) for event in events)
    types = sorted({event["type"] for event in events})
    return [{"type": name, "in": totals[name, "in"], "out": totals[name, "out"]} for name in types]


def events_to_csv(events: list[dict]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, ["time_seconds", "vehicle_id", "type", "direction"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(events)
    return output.getvalue()


# ---------- Video ----------

def looks_like_video(data: bytes) -> bool:
    """Check the first bytes, because a file name can say anything."""
    is_mp4 = data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")   # MP4 and MOV
    is_webm = data[:4] == b"\x1aE\xdf\xa3"
    is_avi = data[:4] == b"RIFF" and data[8:12] == b"AVI "
    return is_mp4 or is_webm or is_avi


def video_info(path: Path) -> dict:
    """Read size and speed, and decide how many frames to skip."""
    video = cv2.VideoCapture(str(path))
    opened, _ = video.read()
    fps = video.get(cv2.CAP_PROP_FPS)
    frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()
    if not opened:
        raise HTTPException(400, "This is not a video I can read. Use MP4, WebM, MOV or AVI.")
    if not 1 <= fps <= 240:
        fps = 30.0                   # some files do not store their speed
    if frames / fps > MAX_SECONDS:
        raise HTTPException(400, f"The video is longer than {MAX_SECONDS} seconds. Please cut it first.")
    step = max(1, round(fps / TARGET_FPS))
    return {"fps": fps, "step": step, "frames": max(frames, 0) // step, "width": width, "height": height}


def draw(frame, objects, start, end, counter):
    """Draw the line, the boxes and the running totals on one frame."""
    size = max(0.6, frame.shape[1] / 1000)
    thick = max(2, round(size * 2))
    start, end = [tuple(round(v) for v in point) for point in (start, end)]
    cv2.line(frame, start, end, (0, 200, 255), thick + 1)
    for item in objects:
        x1, y1, x2, y2 = (round(v) for v in item["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (148, 184, 0), thick)
        cv2.putText(frame, f'{item["label"]} {item["id"]}', (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick)
    cv2.rectangle(frame, (0, 0), (round(330 * size), round(46 * size)), (0, 0, 0), -1)
    cv2.putText(frame, f'In {counter.total("in")}   Out {counter.total("out")}', (round(12 * size), round(33 * size)), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick)
    return frame


def output_size(width: int, height: int) -> tuple[int, int]:
    """Shrink large videos. Video formats want even numbers."""
    scale = min(1, MAX_OUTPUT_WIDTH / width)
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def count_video(path: Path, line: tuple, output: Path) -> dict:
    """Follow every vehicle through the video, count line crossings and write the marked video."""
    info = video_info(path)
    width, height = info["width"], info["height"]
    x1, y1, x2, y2 = line            # shares of the frame, 0 to 1
    start, end = (x1 * width, y1 * height), (x2 * width, y2 * height)
    counter = LineCounter(start, end, margin=0.01 * height)
    size = output_size(width, height)
    fps = info["fps"] / info["step"]
    # VP8 in a WebM file plays in every modern browser and needs no extra program.
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    progress.update(done=0, total=info["frames"])
    frames = 0
    try:
        for frame, objects in track_vehicles(path, info["step"]):
            if frames / fps > MAX_SECONDS:
                break                # the file did not tell us its real length
            for item in objects:
                left, top, right, bottom = item["box"]
                counter.update(item["id"], item["label"], ((left + right) / 2, (top + bottom) / 2), frames / fps)
            writer.write(cv2.resize(draw(frame, objects, start, end, counter), size))
            frames += 1
            progress["done"] = frames
    finally:
        writer.release()
    return {
        "in": counter.total("in"),
        "out": counter.total("out"),
        "by_type": count_by_type(counter.events),
        "events": counter.events,
        "csv": events_to_csv(counter.events),
        "frames": frames,
        "video_seconds": round(frames / fps, 1),
    }


# ---------- Model step ----------

def load_model():
    """Load the model once. Ultralytics downloads the weights if they are missing."""
    if "model" not in loaded:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        MODEL_DIR.mkdir(exist_ok=True)
        try:
            loaded["model"] = YOLO(str(MODEL_DIR / MODEL_NAME))
        except Exception as error:
            print(f"Could not load {MODEL_NAME}: {error}")
            raise HTTPException(503, "Could not get the model weights. Check your internet connection.")
    return loaded["model"]


def track_vehicles(path: Path, step: int):
    """Yield each frame with its vehicles. ByteTrack gives every vehicle a number that stays the same."""
    results = load_model().track(
        str(path),
        stream=True,                 # one frame at a time, so memory stays low
        vid_stride=step,
        tracker="bytetrack.yaml",
        classes=list(VEHICLES),
        agnostic_nms=True,           # one box per vehicle, even if it looks like a car and a truck
        verbose=False,
    )
    for result in results:
        boxes = result.boxes
        objects = []
        if boxes.id is not None:
            objects = [
                {"id": int(vehicle_id), "label": VEHICLES[int(label)], "box": box}
                for vehicle_id, label, box in zip(boxes.id.tolist(), boxes.cls.tolist(), boxes.xyxy.tolist())
            ]
        yield result.orig_img.copy(), objects


# ---------- Web part ----------

async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/count")
async def count_api(
    file: UploadFile = File(...),
    x1: float = Form(0.0, ge=0, le=1),
    y1: float = Form(0.5, ge=0, le=1),
    x2: float = Form(1.0, ge=0, le=1),
    y2: float = Form(0.5, ge=0, le=1),
):
    data = await read_upload(file)
    if not looks_like_video(data):
        raise HTTPException(400, "This is not a video I can read. Use MP4, WebM, MOV or AVI.")
    if math.dist((x1, y1), (x2, y2)) < 0.05:
        raise HTTPException(400, "The line is too short. Move its two ends apart.")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another video is being processed. Please wait for it to finish.")
    name = uuid.uuid4().hex
    source = Path(results_dir.name) / f"{name}.mp4"   # Ultralytics needs a video ending; OpenCV checks the real content
    output = Path(results_dir.name) / f"{name}.webm"
    started = time.perf_counter()
    try:
        source.write_bytes(data)
        # The work is slow, so run it in a worker thread. The page can still ask for progress.
        result = await run_in_threadpool(count_video, source, (x1, y1, x2, y2), output)
    finally:
        busy.release()
        with suppress(OSError):      # Windows can still hold the file; it goes away when the app stops
            source.unlink()
    return {**result, "video_url": f"/results/{output.name}", "seconds": round(time.perf_counter() - started, 1)}


@app.get("/api/progress")
def show_progress():
    return progress


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")
app.mount("/results", StaticFiles(directory=results_dir.name), name="results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8202)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
