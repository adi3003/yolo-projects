"""Run one image through several YOLO versions and compare what they find."""
import argparse
import io
import statistics
import threading
import webbrowser
from collections import Counter
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"          # weights are downloaded here on first use
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image
TIMED_RUNS = 3                       # each model runs 3 times and we keep the middle time

# The smallest model of each version, oldest first.
MODELS = {
    "yolov5nu": "YOLOv5nu",
    "yolov8n": "YOLOv8n",
    "yolov9t": "YOLOv9t",
    "yolov10n": "YOLOv10n",
    "yolo11n": "YOLO11n",
    "yolo12n": "YOLO12n",
    "yolo26n": "YOLO26n",
}

app = FastAPI(title="YOLO version comparison")
loaded = {}                          # model id -> loaded model
model_lock = threading.Lock()        # one image at a time, so the times are fair


# ---------- Plain logic (no model needed) ----------

def choose_models(text: str) -> list[str]:
    """Turn 'yolov8n, yolo26n' into a clean list. Empty text means every model."""
    wanted = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in wanted if name not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model: {unknown[0]}. Choose from {', '.join(MODELS)}.")
    return [name for name in MODELS if name in wanted] or list(MODELS)


def count_labels(objects: list[dict]) -> dict[str, int]:
    """Count objects per label, most common first."""
    return dict(Counter(item["label"] for item in objects).most_common())


def open_image(data: bytes) -> Image.Image:
    """Open an uploaded photo and turn it the right way up."""
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"])
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "The image is too large. Use one below 40 megapixels.")
        # Phones store rotation as a note in the file. Apply it so boxes match what people see.
        return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "This is not an image I can read. Use JPG, PNG, WebP or BMP.")


# ---------- Model step ----------

def load_model(model_id: str):
    """Load a model once. Ultralytics downloads the weights if they are missing."""
    if model_id not in loaded:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        MODEL_DIR.mkdir(exist_ok=True)
        try:
            model = YOLO(str(MODEL_DIR / f"{model_id}.pt"))
        except Exception as error:
            print(f"Could not load {model_id}: {error}")
            raise HTTPException(503, f"Could not get the weights for {MODELS[model_id]}. Check your internet connection.")
        # The first run of any model is slow, so do it now on a blank image and do not time it.
        model.predict(Image.new("RGB", (640, 640)), verbose=False)
        loaded[model_id] = model
    return loaded[model_id]


def run_model(model_id: str, image: Image.Image, confidence: float) -> dict:
    """Run one model and return its boxes, time and size."""
    model = load_model(model_id)
    times = []
    for _ in range(TIMED_RUNS):
        result = model.predict(image, conf=confidence, verbose=False)[0]
        times.append(sum(result.speed.values()))   # prepare + model + clean-up, in ms
    objects = [
        {"label": result.names[int(label)], "score": round(score, 3), "box": [round(v, 1) for v in box]}
        for box, score, label in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())
    ]
    return {
        "ms": round(statistics.median(times), 1),
        "size_mb": round((MODEL_DIR / f"{model_id}.pt").stat().st_size / 1e6, 1),
        "objects": objects,
    }


def compare(image: Image.Image, model_ids: list[str], confidence: float) -> list[dict]:
    """Run every chosen model on the same image, one after the other."""
    results = []
    with model_lock:
        for model_id in model_ids:
            found = run_model(model_id, image, confidence)
            results.append({
                "id": model_id,
                "name": MODELS[model_id],
                "count": len(found["objects"]),
                "labels": count_labels(found["objects"]),
                **found,
            })
    return results


# ---------- Web part ----------

async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/compare")
async def compare_api(
    file: UploadFile = File(...),
    models: str = Form(""),
    confidence: float = Form(0.25, ge=0.05, le=0.95),
):
    image = open_image(await read_upload(file))
    try:
        model_ids = choose_models(models)
    except ValueError as error:
        raise HTTPException(400, str(error))
    # Models are slow, so run them in a worker thread and keep the page responsive.
    results = await run_in_threadpool(compare, image, model_ids, confidence)
    return {"width": image.width, "height": image.height, "results": results}


@app.get("/api/models")
def list_models():
    return [{"id": model_id, "name": name} for model_id, name in MODELS.items()]


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8201)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
