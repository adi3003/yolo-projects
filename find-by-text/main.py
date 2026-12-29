"""Type what to look for and an open-vocabulary YOLO model finds it in your photo."""
import argparse
import io
import os
import re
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
MODEL_NAME = "yoloe-26s-seg.pt"      # YOLOE compares picture areas with text, so it has no fixed class list
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image
MAX_PHRASES = 8
MAX_PHRASE_LENGTH = 60

app = FastAPI(title="Find by text")
loaded = {}
model_lock = threading.Lock()        # the model holds one set of phrases at a time


# ---------- Plain logic (no model needed) ----------

def split_phrases(text: str) -> list[str]:
    """Turn 'red bag, Helmet, helmet' into ['red bag', 'Helmet']. Capital letters do not matter."""
    phrases = {}
    for part in re.split(r"[,;\n]", text):
        phrase = " ".join(part.split())
        if phrase:
            phrases.setdefault(phrase.lower(), phrase)
    phrases = list(phrases.values())
    if not phrases:
        raise ValueError("Type at least one thing to look for, for example: red bag, helmet")
    if len(phrases) > MAX_PHRASES:
        raise ValueError(f"Please use at most {MAX_PHRASES} things at a time.")
    if max(map(len, phrases)) > MAX_PHRASE_LENGTH:
        raise ValueError(f"Each thing can have at most {MAX_PHRASE_LENGTH} letters.")
    return phrases


def summarise(phrases: list[str], objects: list[dict]) -> list[dict]:
    """How many were found for each phrase, and the best score. Phrases with no match stay in the list."""
    summary = []
    for phrase in phrases:
        scores = [item["score"] for item in objects if item["label"] == phrase]
        summary.append({"phrase": phrase, "count": len(scores), "best_score": max(scores, default=None)})
    return summary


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
            from ultralytics import YOLOE
        except ImportError:
            raise HTTPException(503, "The YOLO library is not installed. Run: pip install -r requirements.txt")
        MODEL_DIR.mkdir(exist_ok=True)
        os.chdir(MODEL_DIR)          # Ultralytics saves the text encoder in the current folder
        loaded["model"] = YOLOE(str(MODEL_DIR / MODEL_NAME))
    return loaded["model"]


def find_objects(image: Image.Image, phrases: list[str], confidence: float) -> dict:
    """Give the phrases to the model, then look for them in the image."""
    with model_lock:
        try:
            model = load_model()
            model.set_classes(phrases)   # turns each phrase into numbers with the text encoder
        except HTTPException:
            raise
        except Exception as error:
            print(f"Could not prepare the model: {error}")
            raise HTTPException(503, "Could not get the model files. Check your internet connection.")
        result = model.predict(image, conf=confidence, verbose=False)[0]
    boxes = result.boxes
    objects = [
        {"label": phrases[int(label)], "score": round(score, 3), "box": [round(v, 1) for v in box]}
        for box, score, label in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
    ]
    return {"objects": objects, "ms": round(sum(result.speed.values()), 1)}


# ---------- Web part ----------

async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/find")
async def find_api(
    file: UploadFile = File(...),
    text: str = Form(""),
    confidence: float = Form(0.15, ge=0.05, le=0.95),
):
    try:
        phrases = split_phrases(text)
    except ValueError as error:
        raise HTTPException(400, str(error))
    image = open_image(await read_upload(file))
    # The model is slow, so run it in a worker thread and keep the page responsive.
    found = await run_in_threadpool(find_objects, image, phrases, confidence)
    return {"width": image.width, "height": image.height, "summary": summarise(phrases, found["objects"]), **found}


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
    parser.add_argument("--port", type=int, default=8204)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
