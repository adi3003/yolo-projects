"""Count squats, push-ups and bicep curls in a short video from the angle of the knee or elbow."""
import argparse
import math
import statistics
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
MODEL_NAME = "yolo26n-pose.pt"
MAX_BYTES = 15 * 1024 * 1024
MAX_SECONDS = 60
TARGET_FPS = 15                      # 15 frames per second is enough to follow a rep
MIN_POINT_SCORE = 0.3                # below this the model is guessing where a joint is
MIN_SEEN = 0.5                       # the joints must be visible in at least half of the frames

# The pose model returns 17 body points in the COCO order. We need three of them per side.
ARM = {"left": (5, 7, 9), "right": (6, 8, 10)}          # shoulder, elbow, wrist
LEG = {"left": (11, 13, 15), "right": (12, 14, 16)}     # hip, knee, ankle

# A rep is: straight, then bent, then straight again.
EXERCISES = {
    "squat": {"name": "Squat", "joint": "knee", "points": LEG, "bent": 120, "straight": 155},
    "push-up": {"name": "Push-up", "joint": "elbow", "points": ARM, "bent": 110, "straight": 135},
    "bicep-curl": {"name": "Bicep curl", "joint": "elbow", "points": ARM, "bent": 70, "straight": 140},
}
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

app = FastAPI(title="Exercise counter")
results_dir = tempfile.TemporaryDirectory(prefix="exercise-counter-", ignore_cleanup_errors=True)   # deleted when the app stops
loaded = {}
busy = threading.Lock()              # one video at a time
progress = {"done": 0, "total": 0}


# ---------- Angles and counting (no model needed) ----------

def joint_angle(a, b, c) -> float:
    """Angle at point b, in degrees. A straight arm or leg gives 180."""
    first = math.atan2(a[1] - b[1], a[0] - b[0])
    second = math.atan2(c[1] - b[1], c[0] - b[0])
    angle = abs(math.degrees(first - second)) % 360
    return 360 - angle if angle > 180 else angle


def side_angles(poses: list, points: tuple) -> list:
    """Angle in every frame for one side of the body. None where the joints are not clear."""
    angles = []
    for pose in poses:
        if pose is None or min(pose[i][2] for i in points) < MIN_POINT_SCORE:
            angles.append(None)
        else:
            angles.append(joint_angle(*(pose[i][:2] for i in points)))
    return angles


def pick_side(poses: list, points: dict) -> tuple[str, list]:
    """Use the side of the body that the camera sees best, for the whole video."""
    def visibility(side):
        return sum(min(pose[i][2] for i in points[side]) for pose in poses if pose is not None)

    side = max(points, key=visibility)
    return side, side_angles(poses, points[side])


def clean_angles(angles: list, window: int = 5) -> list[float]:
    """Fill short gaps with a straight line, then use a middle value to remove single bad frames."""
    known = [i for i, angle in enumerate(angles) if angle is not None]
    filled = np.interp(range(len(angles)), known, [angles[i] for i in known])
    half = window // 2
    return [float(statistics.median(filled[max(0, i - half):i + half + 1])) for i in range(len(filled))]


def count_reps(angles: list[float], bent: float, straight: float) -> list[dict]:
    """Find every rep: straight, then bent, then straight again.

    Two limits are used on purpose. With only one, an angle that shakes around it
    would be counted many times.
    """
    reps = []
    start = lowest = None            # start: last straight frame. lowest: deepest frame so far.
    for i, angle in enumerate(angles):
        if angle >= straight:
            if lowest is not None:
                reps.append({"start": start, "lowest": lowest, "end": i})
            start, lowest = i, None
        elif start is not None and angle <= bent and (lowest is None or angle < angles[lowest]):
            lowest = i
    return reps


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
    return {"fps": fps / step, "step": step, "frames": max(frames, 0) // step, "width": width, "height": height}


def read_frames(path: Path, step: int, limit: int):
    """Yield every step-th frame, up to a limit."""
    video = cv2.VideoCapture(str(path))
    try:
        for i in range(limit * step):
            if not video.grab():
                return
            if i % step == 0:
                yield video.retrieve()[1]
    finally:
        video.release()


def output_size(width: int, height: int) -> tuple[int, int]:
    """Make the longer side 640 to 960 pixels, so the drawing is easy to read. Even numbers only."""
    longest = max(width, height)
    scale = min(max(longest, 640), 960) / longest
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def draw(frame, pose, points, angle: float, reps: int):
    """Draw the body, the joint that is measured and the running count."""
    green, yellow, white = (148, 184, 0), (0, 200, 255), (255, 255, 255)
    if pose is not None:
        spots = [(round(x), round(y)) if score >= MIN_POINT_SCORE else None for x, y, score in pose]
        for a, b in SKELETON:
            if spots[a] and spots[b]:
                used = a in points and b in points
                cv2.line(frame, spots[a], spots[b], yellow if used else green, 5 if used else 2, cv2.LINE_AA)
        if spots[points[1]]:
            x, y = spots[points[1]]
            cv2.putText(frame, f"{angle:.0f}", (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(frame, f"{angle:.0f}", (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, white, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (150, 44), (0, 0, 0), -1)
    cv2.putText(frame, f"Reps {reps}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, white, 2, cv2.LINE_AA)
    return frame


def write_video(path: Path, output: Path, info: dict, poses, points, angles, reps):
    """Read the video again and save it with the drawing on top."""
    size = output_size(info["width"], info["height"])
    scale = (size[0] / info["width"], size[1] / info["height"], 1)
    # VP8 in a WebM file plays in every modern browser and needs no extra program.
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"VP80"), info["fps"], size)
    try:
        for i, frame in enumerate(read_frames(path, info["step"], len(poses))):
            pose = None if poses[i] is None else np.array(poses[i]) * scale
            done = sum(rep["end"] <= i for rep in reps)
            writer.write(draw(cv2.resize(frame, size), pose, points, angles[i], done))
    finally:
        writer.release()


def analyse(path: Path, output: Path, exercise: str, bent: float, straight: float) -> dict:
    """Find the body in every frame, measure the angle, count reps and save the marked video."""
    info = video_info(path)
    plan = EXERCISES[exercise]
    progress.update(done=0, total=info["frames"])
    poses = []
    for frame in read_frames(path, info["step"], limit=round(MAX_SECONDS * info["fps"])):
        poses.append(find_pose(frame))
        progress["done"] = len(poses)

    side, raw = pick_side(poses, plan["points"])
    seen = sum(angle is not None for angle in raw) / len(raw)
    if seen < MIN_SEEN:
        joints = "shoulder, elbow and wrist" if plan["joint"] == "elbow" else "hip, knee and ankle"
        raise HTTPException(422, f"I could not see the {joints} clearly. Film one person from the side, with the whole body in view.")
    angles = clean_angles(raw)
    reps = count_reps(angles, bent, straight)
    write_video(path, output, info, poses, plan["points"][side], angles, reps)
    fps = info["fps"]
    return {
        "exercise": exercise,
        "joint": f'{side} {plan["joint"]}',
        "reps": len(reps),
        "rep_list": [
            {"finished_at": round(rep["end"] / fps, 2), "lowest_at": round(rep["lowest"] / fps, 2), "lowest_angle": round(angles[rep["lowest"]])}
            for rep in reps
        ],
        "angles": [round(angle, 1) for angle in angles],
        "fps": round(fps, 3),
        "bent": bent,
        "straight": straight,
        "seen_percent": round(100 * seen),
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


def find_pose(frame) -> list | None:
    """Return 17 body points (x, y, score) for the largest person in the frame."""
    result = load_model().predict(frame, verbose=False)[0]
    if len(result.boxes) == 0:
        return None
    sizes = [width * height for _, _, width, height in result.boxes.xywh.tolist()]
    return result.keypoints.data[sizes.index(max(sizes))].tolist()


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
    exercise: str = Form("squat"),
    bent: float | None = Form(None, ge=10, le=170),
    straight: float | None = Form(None, ge=20, le=180),
):
    data = await read_upload(file)
    if not looks_like_video(data):
        raise HTTPException(400, "This is not a video I can read. Use MP4, WebM, MOV or AVI.")
    if exercise not in EXERCISES:
        raise HTTPException(400, f"Unknown exercise. Choose from {', '.join(EXERCISES)}.")
    bent = EXERCISES[exercise]["bent"] if bent is None else bent
    straight = EXERCISES[exercise]["straight"] if straight is None else straight
    if straight - bent < 10:
        raise HTTPException(400, "The straight angle must be at least 10 degrees more than the bent angle.")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another video is being processed. Please wait for it to finish.")
    name = uuid.uuid4().hex
    source = Path(results_dir.name) / f"{name}.upload"
    output = Path(results_dir.name) / f"{name}.webm"
    started = time.perf_counter()
    try:
        source.write_bytes(data)
        # The work is slow, so run it in a worker thread. The page can still ask for progress.
        result = await run_in_threadpool(analyse, source, output, exercise, bent, straight)
    finally:
        busy.release()
        with suppress(OSError):      # Windows can still hold the file; it goes away when the app stops
            source.unlink()
    return {**result, "video_url": f"/results/{output.name}", "seconds": round(time.perf_counter() - started, 1)}


@app.get("/api/exercises")
def list_exercises():
    return [{"id": key, **{name: plan[name] for name in ("name", "joint", "bent", "straight")}} for key, plan in EXERCISES.items()]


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
    parser.add_argument("--port", type=int, default=8203)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
