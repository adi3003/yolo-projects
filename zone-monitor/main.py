"""Watch an area in a short video: who came in, how long they stayed, and where people stood."""
import argparse
import csv
import io
import tempfile
import threading
import time
import uuid
import webbrowser
from contextlib import suppress
from pathlib import Path

import cv2
import numpy as np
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
TARGET_FPS = 15                      # 15 frames per second is enough to follow a person
MAX_OUTPUT_WIDTH = 960
MAX_CORNERS = 12
GAP_SECONDS = 1.0                    # the model may miss a person for a moment; that does not end the visit
MIN_VISIT_SECONDS = 0.5              # shorter than this is a flicker, not a visit

app = FastAPI(title="Zone monitor")
results_dir = tempfile.TemporaryDirectory(prefix="zone-monitor-", ignore_cleanup_errors=True)   # deleted when the app stops
loaded = {}
busy = threading.Lock()              # one video at a time
progress = {"done": 0, "total": 0}


# ---------- Zone logic (no model needed) ----------

def read_zone(text: str) -> list[tuple[float, float]]:
    """Turn '0,50 100,50 100,100' into corner points. Numbers are percent of the width and height."""
    try:
        corners = [tuple(float(value) for value in pair.split(",")) for pair in text.split()]
        good = all(len(corner) == 2 and all(0 <= value <= 100 for value in corner) for corner in corners)
    except ValueError:
        good = False
    if not good or not 3 <= len(corners) <= MAX_CORNERS:
        raise ValueError(f"The area needs 3 to {MAX_CORNERS} corners like: 0,50 100,50 100,100 0,100")
    return corners


def is_inside(point, corners) -> bool:
    """Draw a line from the point to the right. If it crosses the border an odd number of times, the point is inside."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


class ZoneTimer:
    """Remembers when each person came into the area and when they were last seen in it."""

    def __init__(self, corners):
        self.corners = corners
        self.now_inside = {}         # person id -> visit that has not ended yet
        self.finished = []
        self.peak = 0

    def update(self, seconds: float, people: dict):
        """people is {person id: point where the feet are}."""
        inside = [person for person, feet in people.items() if is_inside(feet, self.corners)]
        for person in inside:
            visit = self.now_inside.setdefault(person, {"person": person, "came": seconds})
            visit["left"] = seconds
        for person, visit in list(self.now_inside.items()):
            if seconds - visit["left"] > GAP_SECONDS:
                self.finished.append(self.now_inside.pop(person))
        self.peak = max(self.peak, len(inside))

    def time_inside(self, person: int) -> float:
        visit = self.now_inside.get(person)
        return visit["left"] - visit["came"] if visit else 0.0

    def visits(self, limit: float) -> list[dict]:
        """Every visit in order. 'long' marks the ones that reached the time limit."""
        result = []
        for visit in sorted([*self.finished, *self.now_inside.values()], key=lambda visit: visit["came"]):
            stayed = visit["left"] - visit["came"]
            if stayed >= MIN_VISIT_SECONDS:
                result.append({
                    "person": visit["person"], "came": round(visit["came"], 1), "left": round(visit["left"], 1),
                    "seconds": round(stayed, 1), "long": stayed >= limit,
                })
        return result


def visits_to_csv(visits: list[dict]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, ["person", "came", "left", "seconds", "long"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(visits)
    return output.getvalue()


# ---------- Video and pictures ----------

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


def output_size(width: int, height: int) -> tuple[int, int]:
    """Shrink large videos. Video formats want even numbers."""
    scale = min(1, MAX_OUTPUT_WIDTH / width)
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def draw(frame, people, corners, timer, limit):
    """Draw the area and every person with the seconds they have spent inside."""
    size = max(0.6, frame.shape[1] / 1000)
    thick = max(2, round(size * 2))
    colour = frame.copy()
    border = np.array(corners, np.int32)
    cv2.fillPoly(colour, [border], (0, 200, 255))
    cv2.addWeighted(colour, 0.18, frame, 0.82, 0, dst=frame)
    cv2.polylines(frame, [border], True, (0, 200, 255), thick)
    for item in people:
        x1, y1, x2, y2 = (round(v) for v in item["box"])
        stayed = timer.time_inside(item["id"])
        shade = (60, 60, 230) if stayed >= limit else (148, 184, 0)   # red after the time limit
        cv2.rectangle(frame, (x1, y1), (x2, y2), shade, thick)
        cv2.putText(frame, f'{item["id"]}: {stayed:.1f} s', (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick)
    return frame


def heat_picture(background, spots: np.ndarray):
    """Paint the places where people stood. Stronger orange means more time."""
    height, width = background.shape[:2]
    heat = cv2.GaussianBlur(spots, (0, 0), width / 40)
    if heat.max() > 0:
        heat /= heat.max()
    strength = (np.sqrt(heat) * 0.85)[..., None]     # the square root keeps short stays visible
    orange = np.full_like(background, (0, 110, 245))
    return (background * (1 - strength) + orange * strength).astype(np.uint8)


def watch_video(path: Path, zone: list, limit: float, video_out: Path, heat_out: Path) -> dict:
    """Follow every person, time their stay in the area and save the marked video and the heat picture."""
    info = video_info(path)
    width, height = info["width"], info["height"]
    corners = [(x * width / 100, y * height / 100) for x, y in zone]
    timer = ZoneTimer(corners)
    spots = np.zeros((height, width), np.float32)
    background = None
    size = output_size(width, height)
    fps = info["fps"] / info["step"]
    # VP8 in a WebM file plays in every modern browser and needs no extra program.
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    progress.update(done=0, total=info["frames"])
    frames = 0
    try:
        for frame, people in track_people(path, info["step"]):
            if frames / fps > MAX_SECONDS:
                break                # the file did not tell us its real length
            if background is None:
                background = frame.copy()
            # Use the feet, not the middle of the body: the feet show where a person stands on the floor.
            feet = {item["id"]: ((item["box"][0] + item["box"][2]) / 2, item["box"][3]) for item in people}
            timer.update(frames / fps, feet)
            for x, y in feet.values():
                spots[min(int(y), height - 1), min(int(x), width - 1)] += 1
            writer.write(cv2.resize(draw(frame, people, corners, timer, limit), size))
            frames += 1
            progress["done"] = frames
    finally:
        writer.release()
    if background is None:
        raise HTTPException(400, "The video has no pictures in it.")
    cv2.imwrite(str(heat_out), cv2.resize(heat_picture(background, spots), size))
    visits = timer.visits(limit)
    stays = [visit["seconds"] for visit in visits]
    return {
        "visits": visits,
        "count": len(visits),
        "peak": timer.peak,
        "average_seconds": round(sum(stays) / len(stays), 1) if stays else 0,
        "long_visits": sum(visit["long"] for visit in visits),
        "csv": visits_to_csv(visits),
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


def track_people(path: Path, step: int):
    """Yield each frame with its people. ByteTrack gives every person a number that stays the same."""
    results = load_model().track(
        str(path),
        stream=True,                 # one frame at a time, so memory stays low
        vid_stride=step,
        tracker="bytetrack.yaml",
        classes=[0],                 # class 0 is "person"
        verbose=False,
    )
    for result in results:
        people = []
        if result.boxes.id is not None:
            people = [{"id": int(person), "box": box} for person, box in zip(result.boxes.id.tolist(), result.boxes.xyxy.tolist())]
        yield result.orig_img.copy(), people


# ---------- Web part ----------

async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/watch")
async def watch_api(
    file: UploadFile = File(...),
    zone: str = Form("0,0 100,0 100,100 0,100"),
    limit: float = Form(5, ge=0.5, le=MAX_SECONDS),
):
    data = await read_upload(file)
    if not looks_like_video(data):
        raise HTTPException(400, "This is not a video I can read. Use MP4, WebM, MOV or AVI.")
    try:
        corners = read_zone(zone)
    except ValueError as error:
        raise HTTPException(400, str(error))
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another video is being processed. Please wait for it to finish.")
    folder, name = Path(results_dir.name), uuid.uuid4().hex
    source = folder / f"{name}.mp4"   # Ultralytics needs a video ending; OpenCV checks the real content
    started = time.perf_counter()
    try:
        source.write_bytes(data)
        # The work is slow, so run it in a worker thread. The page can still ask for progress.
        result = await run_in_threadpool(watch_video, source, corners, limit, folder / f"{name}.webm", folder / f"{name}.jpg")
    finally:
        busy.release()
        with suppress(OSError):      # Windows can still hold the file; it goes away when the app stops
            source.unlink()
    return {**result, "video_url": f"/results/{name}.webm", "heat_url": f"/results/{name}.jpg", "seconds": round(time.perf_counter() - started, 1)}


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
    parser.add_argument("--port", type=int, default=8206)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
