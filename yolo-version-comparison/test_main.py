"""Fast tests use a stand-in for the models. Tests marked `model` run the real ones."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main

client = TestClient(main.app)
SAMPLE = Path(__file__).parent / "samples" / "desk.jpg"


def make_image(width=80, height=60, **save_options) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(output, "JPEG", **save_options)
    return output.getvalue()


def fake_run_model(model_id, image, confidence):
    objects = [
        {"label": "cup", "score": 0.9, "box": [1, 2, 30, 40]},
        {"label": "laptop", "score": 0.8, "box": [5, 5, 60, 50]},
        {"label": "cup", "score": 0.3, "box": [40, 2, 70, 40]},
    ]
    return {"ms": 12.5, "size_mb": 5.4, "objects": [item for item in objects if item["score"] >= confidence]}


def post(data: bytes, **form):
    return client.post("/api/compare", files={"file": ("photo.jpg", data)}, data=form)


def test_choose_models_keeps_version_order():
    assert main.choose_models("yolo26n, yolov8n") == ["yolov8n", "yolo26n"]
    assert main.choose_models("") == list(main.MODELS)


def test_choose_models_refuses_unknown_name():
    with pytest.raises(ValueError, match="yolo99"):
        main.choose_models("yolov8n,yolo99")


def test_count_labels_puts_most_common_first():
    objects = [{"label": "cup"}, {"label": "person"}, {"label": "person"}]
    assert list(main.count_labels(objects).items()) == [("person", 2), ("cup", 1)]


def test_compare_returns_one_result_per_model(monkeypatch):
    monkeypatch.setattr(main, "run_model", fake_run_model)
    data = post(SAMPLE.read_bytes(), models="yolov8n,yolo26n").json()
    assert (data["width"], data["height"]) == (1280, 851)
    assert [item["name"] for item in data["results"]] == ["YOLOv8n", "YOLO26n"]
    assert data["results"][0]["count"] == 3
    assert data["results"][0]["labels"] == {"cup": 2, "laptop": 1}


def test_confidence_reaches_the_model(monkeypatch):
    monkeypatch.setattr(main, "run_model", fake_run_model)
    data = post(make_image(), models="yolov8n", confidence="0.5").json()
    assert data["results"][0]["count"] == 2


def test_rotated_phone_photo_is_turned_upright(monkeypatch):
    monkeypatch.setattr(main, "run_model", fake_run_model)
    exif = Image.Exif()
    exif[0x0112] = 6   # the orientation note a phone writes for a photo taken sideways
    data = post(make_image(80, 60, exif=exif), models="yolov8n").json()
    assert (data["width"], data["height"]) == (60, 80)


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not an image", 400),
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


def test_unknown_model_is_a_400():
    assert post(make_image(), models="yolo99").status_code == 400


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "YOLO version comparison" in client.get("/").text
    assert len(client.get("/api/models").json()) == 7


@pytest.mark.model
@pytest.mark.parametrize("model_id", main.MODELS)
def test_every_version_finds_the_laptop(model_id):
    data = post(SAMPLE.read_bytes(), models=model_id).json()
    result = data["results"][0]
    assert "laptop" in result["labels"]
    assert result["ms"] > 0 and result["size_mb"] > 1
