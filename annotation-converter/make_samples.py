"""Make the sample ZIP files: small pictures of shapes with labels. Some YOLO labels are wrong on purpose."""
import base64
import io
import random
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

import main

SAMPLES = Path(__file__).parent / "samples"
CLASSES = ["circle", "square", "triangle"]
COLOURS = ["#257de0", "#f47230", "#008a17"]
WIDTH, HEIGHT = 320, 240

# File -> extra lines that a person could write by mistake.
MISTAKES = {
    "shapes_1": "0 0.950000 0.500000 0.200000 0.200000\n",     # partly outside on the right
    "shapes_2": "1 1.400000 0.500000 0.100000 0.100000\n",     # completely outside
    "shapes_3": "2 0.500000 0.500000 0.000000 0.100000\n",     # zero width
    "shapes_4": "7 0.500000 0.500000 0.100000 0.100000\n",     # there is no class 7
    "shapes_5": "circle 0.5 0.5\n",                            # not a box line
}


def draw_shape(pen, label, x1, y1, x2, y2):
    if label == 0:
        pen.ellipse((x1, y1, x2, y2), fill=COLOURS[0])
    elif label == 1:
        pen.rectangle((x1, y1, x2, y2), fill=COLOURS[1])
    else:
        pen.polygon([((x1 + x2) / 2, y1), (x1, y2), (x2, y2)], fill=COLOURS[2])


def make_yolo_zip() -> bytes:
    rng = random.Random(7)           # a fixed seed gives the same files every time
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        def save(name, content):
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), content)

        save("data.yaml", "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)))
        for number in range(1, 7):
            image = Image.new("RGB", (WIDTH, HEIGHT), "#f3f4f6")
            pen = ImageDraw.Draw(image)
            lines = ""
            for column in range(3):
                label, size = rng.randrange(3), rng.randint(40, 80)
                x, y = 15 + column * 100 + rng.randint(0, 10), rng.randint(10, HEIGHT - size - 10)
                draw_shape(pen, label, x, y, x + size, y + size)
                lines += f"{label} {(x + size / 2) / WIDTH:.6f} {(y + size / 2) / HEIGHT:.6f} {size / WIDTH:.6f} {size / HEIGHT:.6f}\n"
            picture = io.BytesIO()
            image.save(picture, "PNG")
            save(f"images/shapes_{number}.png", picture.getvalue())
            save(f"labels/shapes_{number}.txt", lines + MISTAKES.get(f"shapes_{number}", ""))
    return output.getvalue()


if __name__ == "__main__":
    SAMPLES.mkdir(exist_ok=True)
    yolo = make_yolo_zip()
    (SAMPLES / "yolo-with-mistakes.zip").write_bytes(yolo)
    for target in ("voc", "coco"):   # clean samples, made with the converter itself
        (SAMPLES / f"{target}.zip").write_bytes(base64.b64decode(main.convert(yolo, target)["zip_base64"]))
    print("Saved:", *(path.name for path in sorted(SAMPLES.glob("*.zip"))))
