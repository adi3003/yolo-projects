"""Convert object detection labels between YOLO, Pascal VOC and COCO, and report bad labels."""
import argparse
import base64
import csv
import io
import json
import math
import re
import threading
import webbrowser
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import uvicorn
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

HERE = Path(__file__).parent
MAX_BYTES = 15 * 1024 * 1024
MAX_FILES = 20_000                   # these two limits stop a "ZIP bomb":
MAX_UNPACKED = 200 * 1024 * 1024     # a tiny ZIP that unpacks into a huge amount of data
MAX_ISSUES_SHOWN = 200               # the page shows this many, report.csv has all of them
IMAGE_ENDINGS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NOT_LABELS = {"classes.txt", "train.txt", "val.txt", "test.txt", "readme.txt", "requirements.txt", "license.txt"}
FORMATS = {"yolo": "YOLO", "voc": "Pascal VOC", "coco": "COCO"}

app = FastAPI(title="Annotation converter")


# Every format is first read into the same simple shape, then written in the new format:
#   images: {name: {"width": 640, "height": 480, "boxes": [(class name, x1, y1, x2, y2), ...]}}
class Dataset:
    def __init__(self):
        self.classes = []            # class names, in order
        self.images = {}
        self.stems = set()           # image names without their ending
        self.issues = []

    def report(self, file: str, problem: str, detail: str, action: str = "left out"):
        self.issues.append({"file": file, "problem": problem, "detail": detail, "action": action})

    def add_image(self, name: str, width, height, source: str) -> bool:
        """Add an image. Refuse it if the size is missing or the name was already used."""
        if not (is_number(width) and is_number(height) and width > 0 and height > 0):
            self.report(source, "no image size", "There is no matching image in the ZIP, and no size in the label file.")
            return False
        # cat.jpg and cat.png would both need cat.txt, so names are compared without the ending.
        stem = str(PurePosixPath(name).with_suffix(""))
        if stem in self.stems:
            self.report(source, "repeated image", f"{name}: this image name was already used.")
            return False
        self.stems.add(stem)
        self.images[name] = {"width": int(width), "height": int(height), "boxes": []}
        return True

    def add_box(self, name: str, label: str, box, source: str):
        """Check one box and keep it if it is usable."""
        image = self.images[name]
        fixed, problem = check_box(box, image["width"], image["height"])
        if problem:
            shown = ", ".join(f"{value:g}" if is_number(value) else str(value)[:20] for value in box)
            action = "cut to the image edge" if fixed else "left out"
            self.report(source, problem, f"{label}: {shown} in a {image['width']} x {image['height']} image", action)
        if fixed:
            image["boxes"].append((label, *fixed))


# ---------- Checks ----------

def is_number(value) -> bool:
    try:
        return math.isfinite(value)
    except (TypeError, OverflowError):   # text, nothing at all, or a number too large to use
        return False


def check_box(box, width: float, height: float):
    """Return (usable box or None, problem or None). Boxes are left, top, right, bottom in pixels."""
    x1, y1, x2, y2 = box
    if not all(is_number(value) for value in box):
        return None, "not a number"
    if x2 <= x1 or y2 <= y1:
        return None, "zero size"
    if x1 >= width or y1 >= height or x2 <= 0 or y2 <= 0:
        return None, "outside the image"
    cut = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
    # Rounding in the label file can move an edge by a tiny amount. That is not a mistake.
    moved = max(abs(old - new) for old, new in zip(box, cut))
    return cut, "partly outside the image" if moved > 1 else None


def safe_name(name: str) -> str:
    """Make a file name from inside a label file safe to use as a path in our own ZIP."""
    parts = re.sub(r"[\x00-\x1f:*?\"<>|]", "_", str(name).replace("\\", "/")).split("/")
    return "/".join(part for part in parts if part.strip(". ")) or "unnamed"


def match_key(path: str) -> str:
    """images/train/cat.jpg and labels/train/cat.txt both become train/cat, so they can be paired."""
    path = PurePosixPath(path)
    folders = [part for part in path.parts[:-1] if part.lower() not in ("images", "labels", "annotations", "jpegimages")]
    return "/".join([*folders, path.stem])


# ---------- Read the ZIP ----------

def open_zip(data: bytes) -> tuple[dict, dict]:
    """Return (label files as text, image sizes). Nothing is written to disk."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
    except (zipfile.BadZipFile, ValueError, NotImplementedError):
        raise ValueError("This is not a ZIP file I can read.")
    if len(entries) > MAX_FILES:
        raise ValueError(f"The ZIP has more than {MAX_FILES} files.")
    # Python never reads more from an entry than the size it declares, so this sum is a real limit.
    if sum(entry.file_size for entry in entries) > MAX_UNPACKED:
        raise ValueError("The ZIP becomes too large when unpacked (more than 200 MB).")

    texts, sizes = {}, {}
    for entry in entries:
        name = entry.filename.replace("\\", "/")
        if name.startswith("/") or re.match("[A-Za-z]:", name) or ".." in name.split("/"):
            raise ValueError(f"The ZIP has an unsafe path: {name[:80]}")
        if entry.flag_bits & 1:
            raise ValueError("The ZIP is locked with a password.")
        ending = PurePosixPath(name).suffix.lower()
        if name.startswith("__MACOSX/") or PurePosixPath(name).name.startswith("."):
            continue
        try:
            if ending in IMAGE_ENDINGS:
                with archive.open(entry) as file, Image.open(file) as image:
                    sizes[name] = image.size          # Pillow reads only the start of the file here
            elif ending in (".txt", ".xml", ".json", ".yaml", ".yml", ".names"):
                texts[name] = archive.read(entry).decode("utf-8-sig", errors="replace")
        except (zipfile.BadZipFile, NotImplementedError, EOFError):
            raise ValueError("The ZIP is damaged or uses a compression I cannot read.")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            continue                                  # a broken image: its labels are reported later
    return texts, sizes


def find_format(texts: dict) -> str:
    """Guess the format from the kind of files in the ZIP."""
    endings = Counter(PurePosixPath(name).suffix.lower() for name in texts if PurePosixPath(name).name.lower() not in NOT_LABELS)
    if endings[".xml"]:
        return "voc"
    if any(name.lower().endswith(".json") and '"annotations"' in text for name, text in texts.items()):
        return "coco"
    if endings[".txt"]:
        return "yolo"
    raise ValueError("No labels found. The ZIP should have YOLO .txt, Pascal VOC .xml or COCO .json files.")


def read_class_list(texts: dict) -> list[str]:
    """Class names from data.yaml, classes.txt or a .names file. Empty if there is none."""
    for name, text in texts.items():
        if name.lower().endswith((".yaml", ".yml")):
            try:
                names = (yaml.safe_load(text) or {}).get("names")
            except (yaml.YAMLError, AttributeError, RecursionError):
                continue
            if isinstance(names, dict) and names and all(isinstance(key, int) and 0 <= key < 10_000 for key in names):
                names = [names.get(i, f"class_{i}") for i in range(max(names) + 1)]
            if isinstance(names, list) and names and all(isinstance(item, (str, int, float)) for item in names):
                return [str(item) for item in names]
    for name, text in texts.items():
        if name.lower().endswith((".names", "classes.txt")):
            return [line.strip() for line in text.splitlines() if line.strip()]
    return []


# ---------- Read each format ----------

def read_yolo(texts: dict, sizes: dict, default_size=None) -> Dataset:
    """YOLO: one .txt per image, one 'class x-centre y-centre width height' line per box, as shares of the image."""
    data = Dataset()
    data.classes = read_class_list(texts)
    known_classes = bool(data.classes)
    by_key = {match_key(name): name for name in sizes}
    by_stem = {PurePosixPath(name).stem: name for name in sizes}
    for file, text in sorted(texts.items()):
        path = PurePosixPath(file)
        if path.suffix.lower() != ".txt" or path.name.lower() in NOT_LABELS:
            continue
        image = by_key.get(match_key(file)) or by_stem.get(path.stem)
        width, height = sizes.get(image) or default_size or (None, None)
        name = safe_name(match_key(image or file) + (PurePosixPath(image).suffix if image else ".jpg"))
        if not data.add_image(name, width, height, file):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            source = f"{file}, line {number}"
            try:
                label, x, y, w, h = line.split()
                label, x, y, w, h = int(label), float(x), float(y), float(w), float(h)
            except ValueError:
                data.report(source, "not a box line", line.strip()[:80])
                continue
            if label < 0 or label >= (len(data.classes) if known_classes else 10_000):
                data.report(source, "unknown class", f"Class number {label} is not in the class list.")
                continue
            while label >= len(data.classes):         # no class list in the ZIP: make up names
                data.classes.append(f"class_{len(data.classes)}")
            box = ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
            data.add_box(name, data.classes[label], box, source)
    if not data.images and data.issues:
        raise ValueError("YOLO labels need the image sizes. Put the images in the ZIP, or type one size for all of them.")
    return data


def read_voc(texts: dict, sizes: dict, default_size=None) -> Dataset:
    """Pascal VOC: one .xml per image, with corner points in pixels."""
    data = Dataset()
    data.classes = read_class_list(texts)
    known_classes = bool(data.classes)
    by_key = {match_key(name): name for name in sizes}
    for file, text in sorted(texts.items()):
        if not file.lower().endswith(".xml"):
            continue
        try:
            if "<!DOCTYPE" in text or "<!ENTITY" in text:
                raise ET.ParseError("Label files do not need a DOCTYPE, and it can hide an attack.")
            root = ET.fromstring(text)
        except (ET.ParseError, ValueError) as error:
            data.report(file, "file not readable", str(error)[:120])
            continue
        size = tuple(to_number(root.findtext(f"size/{side}")) for side in ("width", "height"))
        if not all(is_number(value) and value > 0 for value in size):
            size = sizes.get(by_key.get(match_key(file))) or default_size or (None, None)
        file_name = PurePosixPath(safe_name(root.findtext("filename") or PurePosixPath(file).stem + ".jpg")).name
        name = safe_name(f"{PurePosixPath(match_key(file)).parent}/{file_name}")
        if not data.add_image(name, *size, file):
            continue
        for number, item in enumerate(root.iter("object"), 1):
            source = f"{file}, object {number}"
            label = (item.findtext("name") or "").strip()
            if not label or (known_classes and label not in data.classes):
                data.report(source, "unknown class", f"'{label[:60]}' is not in the class list." if label else "The class name is empty.")
                continue
            if label not in data.classes:
                data.classes.append(label)
            box = tuple(to_number(item.findtext(f"bndbox/{side}")) for side in ("xmin", "ymin", "xmax", "ymax"))
            data.add_box(name, label, box, source)
    if not known_classes:
        data.classes.sort()
    return data


def read_coco(texts: dict, sizes: dict, default_size=None) -> Dataset:
    """COCO: one .json for all images, with left, top, width and height in pixels."""
    data = Dataset()
    for file, text in sorted(texts.items()):
        if not file.lower().endswith(".json"):
            continue
        try:
            content = json.loads(text)
            categories = {item["id"]: str(item["name"]) for item in content["categories"]}
            images = [(item["id"], str(item["file_name"]), item.get("width"), item.get("height")) for item in content["images"]]
            annotations = list(content["annotations"])
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
            data.report(file, "file not readable", f"{type(error).__name__}: {error}"[:120])
            continue
        for _, label in sorted(categories.items(), key=lambda item: str(item[0]).zfill(12)):
            if label not in data.classes:
                data.classes.append(label)
        names = {}
        for image_id, file_name, width, height in images:
            name = safe_name(file_name)
            if data.add_image(name, width, height, f"{file}, image {image_id}"):
                names[image_id] = name
        for number, item in enumerate(annotations, 1):
            source = f"{file}, annotation {number}"
            try:
                name, label, (x, y, w, h) = names.get(item["image_id"]), categories.get(item["category_id"]), item["bbox"]
                box = (x, y, x + w, y + h)
            except (KeyError, TypeError, ValueError):
                data.report(source, "not a box line", "It needs image_id, category_id and a bbox with 4 numbers.")
                continue
            if name is None:
                data.report(source, "unknown image", f"Image {item['image_id']} is not in the image list.")
            elif label is None:
                data.report(source, "unknown class", f"Class number {item['category_id']} is not in the class list.")
            elif item.get("iscrowd"):
                data.report(source, "crowd region", f"{label}: this marks a group, not one object.")
            else:
                data.add_box(name, label, box, source)
    return data


def to_number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


# ---------- Write each format ----------

def label_path(folder: str, image_name: str, ending: str) -> str:
    return str(PurePosixPath(folder) / PurePosixPath(image_name).with_suffix(ending))


def write_yolo(data: Dataset) -> dict[str, str]:
    numbers = {label: i for i, label in enumerate(data.classes)}
    files = {
        "classes.txt": "\n".join(data.classes) + "\n",
        "data.yaml": yaml.safe_dump({"path": ".", "train": "images", "val": "images", "names": dict(enumerate(data.classes))}, sort_keys=False, allow_unicode=True),
    }
    for name, image in data.images.items():
        lines = []
        for label, x1, y1, x2, y2 in image["boxes"]:
            w, h = image["width"], image["height"]
            values = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
            lines.append(" ".join([str(numbers[label]), *(f"{value:.6f}" for value in values)]) + "\n")
        files[label_path("labels", name, ".txt")] = "".join(lines)
    return files


def whole_pixels(x1, y1, x2, y2, width, height) -> list[int]:
    """VOC uses whole pixels. Keep even a very thin box at least one pixel wide."""
    left, top = min(round(x1), width - 1), min(round(y1), height - 1)
    return [left, top, max(round(x2), left + 1), max(round(y2), top + 1)]


def write_voc(data: Dataset) -> dict[str, str]:
    files = {}
    for name, image in data.images.items():
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = PurePosixPath(name).name
        size = ET.SubElement(root, "size")
        for tag, value in (("width", image["width"]), ("height", image["height"]), ("depth", 3)):
            ET.SubElement(size, tag).text = str(value)
        for label, *box in image["boxes"]:
            item = ET.SubElement(root, "object")
            for tag, value in (("name", label), ("difficult", "0")):
                ET.SubElement(item, tag).text = value
            corners = ET.SubElement(item, "bndbox")
            for tag, value in zip(("xmin", "ymin", "xmax", "ymax"), whole_pixels(*box, image["width"], image["height"])):
                ET.SubElement(corners, tag).text = str(value)
        ET.indent(root)
        files[label_path("Annotations", name, ".xml")] = ET.tostring(root, encoding="unicode")
    return files


def write_coco(data: Dataset) -> dict[str, str]:
    numbers = {label: i for i, label in enumerate(data.classes, 1)}
    images, annotations = [], []
    for image_id, (name, image) in enumerate(data.images.items(), 1):
        images.append({"id": image_id, "file_name": name, "width": image["width"], "height": image["height"]})
        for label, x1, y1, x2, y2 in image["boxes"]:
            w, h = x2 - x1, y2 - y1
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": numbers[label],
                "bbox": [round(value, 2) for value in (x1, y1, w, h)], "area": round(w * h, 2), "iscrowd": 0,
            })
    categories = [{"id": number, "name": label} for label, number in numbers.items()]
    return {"annotations.json": json.dumps({"images": images, "annotations": annotations, "categories": categories}, ensure_ascii=False)}


READERS = {"yolo": read_yolo, "voc": read_voc, "coco": read_coco}
WRITERS = {"yolo": write_yolo, "voc": write_voc, "coco": write_coco}


# ---------- Put it together ----------

def issues_to_csv(issues: list[dict]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, ["file", "problem", "detail", "action"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(issues)
    return output.getvalue()


def make_zip(files: dict[str, str]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return output.getvalue()


def convert(zip_bytes: bytes, target: str, default_size=None) -> dict:
    """Read the labels, check them, and write them in the new format."""
    texts, sizes = open_zip(zip_bytes)
    source = find_format(texts)
    data = READERS[source](texts, sizes, default_size)
    if not data.images:
        raise ValueError("No usable label files were found. " + (data.issues[0]["detail"] if data.issues else ""))
    boxes = Counter(box[0] for image in data.images.values() for box in image["boxes"])
    files = {**WRITERS[target](data), "report.csv": issues_to_csv(data.issues)}
    return {
        "from": FORMATS[source],
        "to": FORMATS[target],
        "images": len(data.images),
        "boxes": sum(boxes.values()),
        "empty_images": sum(not image["boxes"] for image in data.images.values()),
        "classes": [{"name": label, "boxes": boxes[label]} for label in data.classes],
        "problems": dict(Counter(issue["problem"] for issue in data.issues).most_common()),
        "issues": data.issues[:MAX_ISSUES_SHOWN],
        "zip_base64": base64.b64encode(make_zip(files)).decode(),
    }


# ---------- Web part ----------

async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file, refusing empty and very large ones."""
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    return data


@app.post("/api/convert")
async def convert_api(
    file: UploadFile = File(...),
    target: str = Form(...),
    width: int | None = Form(None, ge=1, le=100_000),
    height: int | None = Form(None, ge=1, le=100_000),
):
    data = await read_upload(file)
    if target not in FORMATS:
        raise HTTPException(400, f"Unknown format. Choose from {', '.join(FORMATS)}.")
    if (width is None) != (height is None):
        raise HTTPException(400, "Type both the width and the height, or leave both empty.")
    default_size = (width, height) if width else None
    try:
        return await run_in_threadpool(convert, data, target, default_size)
    except ValueError as error:
        raise HTTPException(400, str(error))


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
    parser.add_argument("--port", type=int, default=8205)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
