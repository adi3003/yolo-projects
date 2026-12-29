import base64
import io
import json
import struct
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import make_samples

client = TestClient(main.app)
SAMPLES = Path(__file__).parent / "samples"


def make_zip(files: dict) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return output.getvalue()


def picture(width, height) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (width, height)).save(output, "PNG")
    return output.getvalue()


def yolo_zip(lines: str) -> bytes:
    """One 200 x 100 image with two classes."""
    return make_zip({"classes.txt": "cat\ndog\n", "images/a.png": picture(200, 100), "labels/a.txt": lines})


def convert(data: bytes, target: str, **options) -> tuple[dict, dict]:
    """Convert and also return the files inside the new ZIP."""
    result = main.convert(data, target, **options)
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(result["zip_base64"])))
    return result, {name: archive.read(name).decode() for name in archive.namelist()}


def post(data: bytes, target="coco", **form):
    return client.post("/api/convert", files={"file": ("labels.zip", data)}, data={"target": target, **form})


# ---------- Known answers ----------

def test_yolo_to_coco_known_box():
    # Centre (100, 50), size 40 x 20, so the top left corner is (80, 40).
    _, files = convert(yolo_zip("1 0.5 0.5 0.2 0.2"), "coco")
    coco = json.loads(files["annotations.json"])
    assert coco["annotations"][0]["bbox"] == [80, 40, 40, 20]
    assert coco["annotations"][0]["category_id"] == 2
    assert coco["categories"] == [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
    assert coco["images"] == [{"id": 1, "file_name": "a.png", "width": 200, "height": 100}]


def test_yolo_to_voc_known_box():
    _, files = convert(yolo_zip("0 0.5 0.5 0.2 0.2"), "voc")
    text = files["Annotations/a.xml"]
    assert "<name>cat</name>" in text
    for part in ("<xmin>80</xmin>", "<ymin>40</ymin>", "<xmax>120</xmax>", "<ymax>60</ymax>"):
        assert part in text


def test_voc_to_yolo_known_box():
    xml = """<annotation><filename>b.jpg</filename><size><width>200</width><height>100</height></size>
      <object><name>dog</name><bndbox><xmin>80</xmin><ymin>40</ymin><xmax>120</xmax><ymax>60</ymax></bndbox></object></annotation>"""
    _, files = convert(make_zip({"b.xml": xml}), "yolo")
    assert files["labels/b.txt"] == "0 0.500000 0.500000 0.200000 0.200000\n"
    assert files["classes.txt"] == "dog\n"


@pytest.mark.parametrize("path", [["voc"], ["coco"], ["voc", "coco"], ["coco", "voc"]])
def test_going_there_and_back_moves_no_edge_by_more_than_a_pixel(path):
    data = (SAMPLES / "yolo-with-mistakes.zip").read_bytes()
    _, before = convert(data, "yolo")
    for target in [*path, "yolo"]:
        data = base64.b64decode(main.convert(data, target)["zip_base64"])
    after = zipfile.ZipFile(io.BytesIO(data))
    label_files = [name for name in before if name.startswith("labels/")]
    assert len(label_files) == 6
    for name in label_files:
        for old, new in zip(before[name].splitlines(), after.read(name).decode().splitlines(), strict=True):
            old, new = old.split(), new.split()
            assert old[0] == new[0]                      # same class
            assert all(abs(float(a) - float(b)) * 320 <= 1 for a, b in zip(old[1:], new[1:]))


# ---------- Bad labels ----------

@pytest.mark.parametrize("line, problem, kept", [
    ("0 0.95 0.5 0.2 0.2", "partly outside the image", 1),
    ("0 1.5 0.5 0.2 0.2", "outside the image", 0),
    ("0 0.5 0.5 0 0.2", "zero size", 0),
    ("0 0.5 0.5 -0.1 0.2", "zero size", 0),
    ("5 0.5 0.5 0.2 0.2", "unknown class", 0),
    ("-1 0.5 0.5 0.2 0.2", "unknown class", 0),
    ("0 nan 0.5 0.2 0.2", "not a number", 0),
    ("0 0.5 0.5 0.2", "not a box line", 0),
    ("cat 0.5 0.5 0.2 0.2", "not a box line", 0),
])
def test_each_kind_of_mistake_is_reported(line, problem, kept):
    result, files = convert(yolo_zip(line), "coco")
    assert result["problems"] == {problem: 1}
    assert result["boxes"] == kept
    assert problem in files["report.csv"]


def test_box_that_is_partly_outside_is_cut():
    _, files = convert(yolo_zip("0 0.95 0.5 0.2 0.2"), "coco")
    assert json.loads(files["annotations.json"])["annotations"][0]["bbox"] == [170, 40, 30, 20]


def test_tiny_rounding_is_not_a_mistake():
    assert convert(yolo_zip("0 0.5 0.5 1.000002 1.000002"), "coco")[0]["problems"] == {}


def test_bad_coco_entries_are_reported():
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}, {"id": 2, "file_name": "b.jpg"}],
        "categories": [{"id": 3, "name": "cat"}],
        "annotations": [
            {"image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20]},
            {"image_id": 1, "category_id": 9, "bbox": [10, 10, 20, 20]},
            {"image_id": 7, "category_id": 3, "bbox": [10, 10, 20, 20]},
            {"image_id": 1, "category_id": 3, "bbox": [10, 10]},
            {"image_id": 1, "category_id": 3, "bbox": ["1", "2", "3", "4"]},
            {"image_id": 1, "category_id": 3, "bbox": [1, 1, 10 ** 400, 5]},
            {"image_id": 1, "category_id": 3, "bbox": [0, 0, 200, 100], "iscrowd": 1},
        ],
    }
    result, _ = convert(make_zip({"instances.json": json.dumps(coco)}), "yolo")
    assert result["boxes"] == 1
    assert result["problems"] == {"not a number": 2, "no image size": 1, "unknown class": 1, "unknown image": 1, "not a box line": 1, "crowd region": 1}


def test_bad_voc_file_does_not_stop_the_others():
    good = "<annotation><size><width>10</width><height>10</height></size></annotation>"
    bomb = '<!DOCTYPE x [<!ENTITY a "aaaa">]><annotation>&a;</annotation>'
    result, _ = convert(make_zip({"a.xml": good, "b.xml": "<annotation>", "c.xml": bomb}), "yolo")
    assert (result["images"], result["empty_images"], result["problems"]) == (1, 1, {"file not readable": 2})


def test_two_images_with_the_same_name_do_not_overwrite_each_other():
    coco = {"categories": [], "annotations": [], "images": [
        {"id": i, "file_name": name, "width": 10, "height": 10} for i, name in enumerate(["cat.jpg", "cat.png"])]}
    assert convert(make_zip({"a.json": json.dumps(coco)}), "yolo")[0]["problems"] == {"repeated image": 1}


def test_yolo_without_images_needs_a_size():
    data = make_zip({"classes.txt": "cat", "labels/a.txt": "0 0.5 0.5 0.2 0.2"})
    assert "image sizes" in post(data).json()["detail"]
    assert post(data, width=200, height=100).json()["boxes"] == 1
    assert post(data, width=200).status_code == 400


def test_images_in_train_and_val_folders_are_paired():
    data = make_zip({
        "images/train/a.png": picture(200, 100), "images/val/a.png": picture(50, 50),
        "labels/train/a.txt": "0 0.5 0.5 0.2 0.2", "labels/val/a.txt": "0 0.5 0.5 0.2 0.2",
    })
    _, files = convert(data, "coco")
    images = json.loads(files["annotations.json"])["images"]
    assert {(item["file_name"], item["width"]) for item in images} == {("train/a.png", 200), ("val/a.png", 50)}


# ---------- Unsafe files ----------

@pytest.mark.parametrize("name", ["../evil.txt", "/etc/evil.txt", "C:/evil.txt", "a/../../evil.txt", "..\\evil.txt"])
def test_unsafe_paths_are_refused(name):
    reply = post(make_zip({name: "0 0.5 0.5 0.2 0.2"}))
    assert reply.status_code == 400
    assert "unsafe path" in reply.json()["detail"]


def test_unsafe_names_inside_label_files_are_cleaned():
    coco = {"images": [{"id": 1, "file_name": "../../evil.jpg", "width": 10, "height": 10}], "categories": [], "annotations": []}
    _, files = convert(make_zip({"a.json": json.dumps(coco)}), "yolo")
    assert "labels/evil.txt" in files
    assert not any(".." in name for name in files)


def test_zip_bomb_is_refused():
    bomb = make_zip({f"{i}.txt": b"0" * 60_000_000 for i in range(4)})
    assert len(bomb) < main.MAX_BYTES
    assert "too large" in post(bomb).json()["detail"]


def test_zip_that_lies_about_its_size_is_refused():
    data = bytearray(make_zip({"classes.txt": "cat", "a.txt": b"0" * 1_000_000}))
    entry = data.rindex(b"PK\x01\x02")                       # the list entry for a.txt
    data[entry + 24:entry + 28] = struct.pack("<I", 10)      # claim that it holds only 10 bytes
    assert post(bytes(data)).status_code == 400


def test_too_many_files_are_refused(monkeypatch):
    monkeypatch.setattr(main, "MAX_FILES", 2)
    assert "more than" in post(make_zip({"1.txt": "", "2.txt": "", "3.txt": ""})).json()["detail"]


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not a zip", 400),
    (make_zip({"photo.jpg": b"x"}), 400),
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


# ---------- Samples and page ----------

def test_sample_has_the_five_mistakes_we_put_in():
    data = post((SAMPLES / "yolo-with-mistakes.zip").read_bytes()).json()
    assert (data["images"], data["boxes"], sum(data["problems"].values())) == (6, 19, 5)
    assert sum(item["boxes"] for item in data["classes"]) == 19


def test_sample_files_match_the_script():
    names = zipfile.ZipFile(SAMPLES / "yolo-with-mistakes.zip").namelist()
    assert names == zipfile.ZipFile(io.BytesIO(make_samples.make_yolo_zip())).namelist()


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Annotation converter" in client.get("/").text
    assert post(yolo_zip("0 0.5 0.5 0.2 0.2"), target="xyz").status_code == 400
