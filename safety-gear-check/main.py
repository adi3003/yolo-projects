"""Check a work site photo: who is wearing a helmet and a safety vest, and who is not."""
import argparse
import io
import math
import os
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"          # weights are downloaded here on first use
MODEL_NAME = "yoloe-26s-seg.pt"      # YOLOE finds things from words, so no training is needed
WORDS = ["person", "hard hat", "safety vest"]
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image
MIN_PERSON_HEIGHT = 60               # pixels. A helmet on a smaller person is only a few dots.

# Where each item should be on the body, as a share of the person's box: top and bottom.
BODY_PART = {"helmet": (-0.05, 0.30), "vest": (0.10, 0.80)}

app = FastAPI(title="Safety gear check")
loaded = {}
model_lock = threading.Lock()


# ---------- Matching logic (no model needed) ----------

def body_area(person: list[float], gear: str) -> tuple:
    """The part of a person's box where this item should be."""
    x1, y1, x2, y2 = person
    top, bottom = BODY_PART[gear]
    return x1, y1 + top * (y2 - y1), x2, y1 + bottom * (y2 - y1)


def centre(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def who_wears(people: list, items: list, gear: str) -> set[int]:
    """Give each helmet or vest to one person, and return the numbers of the people who have one.

    An item belongs to a person when its middle is in the right part of their box.
    If two people overlap, the closer one gets it.
    """
    wearing = set()
    for item in items:
        x, y = centre(item)
        choices = []
        for number, person in enumerate(people):
            x1, y1, x2, y2 = area = body_area(person, gear)
            if x1 <= x <= x2 and y1 <= y <= y2:
                choices.append((math.dist((x, y), centre(area)), number))
        if choices:
            wearing.add(min(choices)[1])
    return wearing


def check_people(objects: list[dict], needed: list[str]) -> list[dict]:
    """Decide for every person: 'ok', 'missing' or 'too small to check'."""
    people = [item for item in objects if item["label"] == "person"]
    boxes = [item["box"] for item in people]
    helmets = who_wears(boxes, [item["box"] for item in objects if item["label"] == "hard hat"], "helmet")
    vests = who_wears(boxes, [item["box"] for item in objects if item["label"] == "safety vest"], "vest")
    checked = []
    for number, person in enumerate(people):
        has = {"helmet": number in helmets, "vest": number in vests}
        missing = [gear for gear in needed if not has[gear]]
        if person["box"][3] - person["box"][1] < MIN_PERSON_HEIGHT and missing:
            status = "too small to check"
        else:
            status = "missing" if missing else "ok"
        checked.append({"number": number + 1, "box": person["box"], "score": person["score"], **has, "missing": missing, "status": status})
    return checked


def choose_gear(text: str) -> list[str]:
    """Turn 'helmet,vest' into a clean list."""
    needed = [name.strip() for name in text.split(",") if name.strip()]
    if not needed or any(name not in BODY_PART for name in needed):
        raise ValueError("Choose helmet, vest or both.")
    return [name for name in BODY_PART if name in needed]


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
    """Load the model once and give it our words. Ultralytics downloads the weights if they are missing."""
    if "model" not in loaded:
        try:
            from ultralytics import YOLOE
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        MODEL_DIR.mkdir(exist_ok=True)
        os.chdir(MODEL_DIR)          # Ultralytics saves the text encoder in the current folder
        try:
            model = YOLOE(str(MODEL_DIR / MODEL_NAME))
            model.set_classes(WORDS)
        except Exception as error:
            print(f"Could not prepare the model: {error}")
            raise HTTPException(503, "Could not get the model files. Check your internet connection.")
        loaded["model"] = model
    return loaded["model"]


def find_objects(image: Image.Image, confidence: float) -> list[dict]:
    with model_lock:
        result = load_model().predict(image, conf=confidence, verbose=False)[0]
    boxes = result.boxes
    return [
        {"label": WORDS[int(label)], "score": round(score, 3), "box": [round(v, 1) for v in box]}
        for box, score, label in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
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


@app.post("/api/check")
async def check_api(
    file: UploadFile = File(...),
    needed: str = Form("helmet,vest"),
    confidence: float = Form(0.1, ge=0.05, le=0.95),
):
    image = open_image(await read_upload(file))
    try:
        gear = choose_gear(needed)
    except ValueError as error:
        raise HTTPException(400, str(error))
    # The model is slow, so run it in a worker thread and keep the page responsive.
    objects = await run_in_threadpool(find_objects, image, confidence)
    people = check_people(objects, gear)
    return {
        "width": image.width,
        "height": image.height,
        "people": people,
        "gear": [item for item in objects if item["label"] != "person"],
        "ok": sum(person["status"] == "ok" for person in people),
        "missing": sum(person["status"] == "missing" for person in people),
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
    parser.add_argument("--port", type=int, default=8208)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
