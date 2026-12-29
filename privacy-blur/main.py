"""Hide people, vehicles or screens in a photo before you share it."""
import argparse
import base64
import io
import threading
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"          # weights are downloaded here on first use
MODEL_NAME = "yolo26n-seg.pt"        # this model returns the outline of each object, not only a box
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image
STYLES = ("pixels", "blur", "solid")

# What can be hidden, with the COCO class numbers for each.
KINDS = {
    "person": [0],
    "vehicle": [2, 3, 5, 7],         # car, motorcycle, bus, truck (this also hides number plates)
    "screen": [62, 63, 67],          # tv, laptop, cell phone
}

app = FastAPI(title="Privacy blur")
loaded = {}
model_lock = threading.Lock()


# ---------- Plain logic (no model needed) ----------

def choose_classes(text: str) -> list[int]:
    """Turn 'person,screen' into class numbers."""
    wanted = [name.strip() for name in text.split(",") if name.strip()]
    if not wanted or any(name not in KINDS for name in wanted):
        raise ValueError(f"Choose at least one of: {', '.join(KINDS)}.")
    return sorted({number for name in wanted for number in KINDS[name]})


def read_numbers(text: str) -> set[int]:
    """Turn '0,2' into {0, 2}: the objects that should stay visible."""
    try:
        return {int(part) for part in text.split(",") if part.strip()}
    except ValueError:
        raise ValueError("The list of objects to keep should look like: 0,2")


def make_mask(outline, box, width: int, height: int) -> np.ndarray:
    """Mark the pixels to hide. A little is added around the edge, so hair and fingers are covered too."""
    x1, y1, x2, y2 = box
    if len(outline) < 3:             # no usable outline: hide the whole box, which is the safe choice
        outline = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 255)
    extra = max(2, round(0.03 * max(x2 - x1, y2 - y1)))
    return cv2.dilate(mask, np.ones((2 * extra + 1, 2 * extra + 1), np.uint8))


def hide(picture: np.ndarray, mask: np.ndarray, style: str):
    """Cover the marked pixels. Changes the picture directly."""
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0:
        return
    area = picture[y:y + h, x:x + w]
    longest = max(w, h)
    if style == "solid":
        cover = np.full_like(area, 45)
    elif style == "blur":
        cover = cv2.GaussianBlur(area, (0, 0), longest / 12)
    else:                            # make it tiny, then large again: 10 blocks along the longer side
        tiny = (max(1, round(10 * w / longest)), max(1, round(10 * h / longest)))
        cover = cv2.resize(cv2.resize(area, tiny, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
    marked = mask[y:y + h, x:x + w] > 0
    area[marked] = cover[marked]


def hide_objects(image: Image.Image, objects: list[dict], keep: set[int], style: str) -> np.ndarray:
    """Hide every object that is not in the keep list."""
    picture = np.array(image)
    for item in objects:
        if item["id"] not in keep:
            hide(picture, make_mask(item["outline"], item["box"], image.width, image.height), style)
    return picture


def to_jpeg(picture: np.ndarray) -> str:
    """Save as a new JPEG. This also drops hidden photo details such as the GPS position."""
    output = io.BytesIO()
    Image.fromarray(picture).save(output, "JPEG", quality=92)
    return base64.b64encode(output.getvalue()).decode()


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


def find_objects(image: Image.Image, classes: list[int], confidence: float) -> list[dict]:
    """Find the objects to hide, with their outlines."""
    with model_lock:
        result = load_model().predict(image, classes=classes, conf=confidence, verbose=False)[0]
    if result.masks is None:
        return []
    boxes = result.boxes
    rows = zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), result.masks.xy)
    return [
        {"id": i, "label": result.names[int(label)], "score": round(score, 3), "box": [round(v, 1) for v in box], "outline": outline}
        for i, (box, score, label, outline) in enumerate(rows)
    ]


# ---------- Web part ----------

async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/hide")
async def hide_api(
    file: UploadFile = File(...),
    kinds: str = Form("person"),
    style: str = Form("pixels"),
    keep: str = Form(""),
    confidence: float = Form(0.2, ge=0.05, le=0.95),
):
    image = open_image(await read_upload(file))
    try:
        classes, visible = choose_classes(kinds), read_numbers(keep)
    except ValueError as error:
        raise HTTPException(400, str(error))
    if style not in STYLES:
        raise HTTPException(400, f"Unknown style. Choose from {', '.join(STYLES)}.")
    # The model is slow, so run it in a worker thread and keep the page responsive.
    objects = await run_in_threadpool(find_objects, image, classes, confidence)
    picture = await run_in_threadpool(hide_objects, image, objects, visible, style)
    return {
        "width": image.width,
        "height": image.height,
        "objects": [{**{key: item[key] for key in ("id", "label", "score", "box")}, "hidden": item["id"] not in visible} for item in objects],
        "image_base64": to_jpeg(picture),
    }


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
    parser.add_argument("--port", type=int, default=8207)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
