"""Fast tests use a stand-in for the model. Tests marked `model` run the real one."""
import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main

client = TestClient(main.app)
SAMPLES = Path(__file__).parent / "samples"
BOX = [60, 40, 140, 160]
OUTLINE = [(60, 40), (140, 40), (140, 160), (60, 160)]


def noise(width=200, height=200) -> np.ndarray:
    """A picture with random pixels, so any change is easy to see."""
    return np.random.default_rng(1).integers(0, 256, (height, width, 3), np.uint8)


def to_file(picture, **options) -> bytes:
    output = io.BytesIO()
    Image.fromarray(picture).save(output, options.pop("format", "PNG"), **options)
    return output.getvalue()


def fake_find_objects(image, classes, confidence):
    return [
        {"id": 0, "label": "person", "score": 0.9, "box": BOX, "outline": OUTLINE},
        {"id": 1, "label": "person", "score": 0.8, "box": [160, 10, 190, 60], "outline": []},
    ]


def post(data: bytes, **form):
    return client.post("/api/hide", files={"file": ("photo.png", data)}, data=form)


def result_picture(reply) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(base64.b64decode(reply.json()["image_base64"]))))


@pytest.mark.parametrize("style", main.STYLES)
def test_hides_inside_and_leaves_the_rest_alone(style):
    before = noise()
    after = before.copy()
    mask = main.make_mask(OUTLINE, BOX, 200, 200)
    main.hide(after, mask, style)
    changed = (before != after).any(axis=2)
    assert changed[mask > 0].mean() > 0.95           # nearly every marked pixel is different
    assert not changed[mask == 0].any()              # nothing else was touched


@pytest.mark.parametrize("style", main.STYLES)
def test_fine_detail_is_gone(style):
    picture = noise()
    main.hide(picture, main.make_mask(OUTLINE, BOX, 200, 200), style)
    neighbours = np.abs(np.diff(picture[60:140, 80:120].astype(int), axis=1))
    assert np.median(neighbours) < 5                 # in the random picture this is about 75


def test_mask_reaches_a_little_past_the_outline():
    mask = main.make_mask(OUTLINE, BOX, 200, 200)
    assert mask[100, 58] and mask[100, 142] and not mask[100, 50]


def test_missing_outline_hides_the_whole_box():
    mask = main.make_mask([], BOX, 200, 200)
    assert mask[41, 61] and mask[159, 139]


def test_choose_classes():
    assert main.choose_classes("person, screen") == [0, 62, 63, 67]
    for bad in ("", "dog"):
        with pytest.raises(ValueError):
            main.choose_classes(bad)


def test_api_can_keep_one_person_visible(monkeypatch):
    monkeypatch.setattr(main, "find_objects", fake_find_objects)
    picture = np.full((200, 200, 3), 255, np.uint8)
    reply = post(to_file(picture), style="solid", keep="1")
    assert [item["hidden"] for item in reply.json()["objects"]] == [True, False]
    after = result_picture(reply)
    assert after[100, 100].max() < 80 and after[30, 175].min() > 240


def test_result_has_no_hidden_photo_details(monkeypatch):
    monkeypatch.setattr(main, "find_objects", fake_find_objects)
    exif = Image.Exif()
    exif[0x010E] = "taken at my home"
    reply = post(to_file(noise(), format="JPEG", exif=exif))
    assert b"taken at my home" not in base64.b64decode(reply.json()["image_base64"])


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not an image", 400),
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


@pytest.mark.parametrize("form", [{"kinds": "dog"}, {"style": "magic"}, {"keep": "a,b"}])
def test_bad_settings_are_refused(form):
    assert post(to_file(noise()), **form).status_code == 400


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Privacy blur" in client.get("/").text


@pytest.mark.model
def test_real_model_hides_both_workers():
    photo = (SAMPLES / "workers.jpg").read_bytes()
    reply = post(photo, kinds="person", style="solid")
    assert len(reply.json()["objects"]) >= 2
    assert result_picture(reply)[400, 165].max() < 80      # the middle of the worker on the left
