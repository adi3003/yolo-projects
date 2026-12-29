"""Fast tests use a stand-in for the model. Tests marked `model` run the real one."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main

client = TestClient(main.app)
SAMPLES = Path(__file__).parent / "samples"


def make_image(width=80, height=60) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(output, "PNG")
    return output.getvalue()


def fake_find_objects(image, phrases, confidence):
    """Pretend the first phrase was found twice and the others were not found."""
    objects = [{"label": phrases[0], "score": score, "box": [1, 2, 30, 40]} for score in (0.4, 0.8)]
    return {"objects": objects, "ms": 10.0}


def post(data: bytes, text="red bag, helmet", **form):
    return client.post("/api/find", files={"file": ("photo.png", data)}, data={"text": text, **form})


@pytest.mark.parametrize("text, expected", [
    ("red bag, helmet", ["red bag", "helmet"]),
    ("  red   bag ;helmet\nblue car,,", ["red bag", "helmet", "blue car"]),
    ("Helmet, helmet, HELMET", ["Helmet"]),
    ("लाल बैग", ["लाल बैग"]),
])
def test_split_phrases(text, expected):
    assert main.split_phrases(text) == expected


@pytest.mark.parametrize("text", ["", " , ;\n ", ",".join("abcdefghi"), "x" * 61])
def test_bad_phrases_are_refused(text):
    with pytest.raises(ValueError):
        main.split_phrases(text)
    assert post(make_image(), text=text).status_code == 400


def test_api_keeps_phrases_that_were_not_found(monkeypatch):
    monkeypatch.setattr(main, "find_objects", fake_find_objects)
    data = post(make_image()).json()
    assert (data["width"], data["height"]) == (80, 60)
    assert data["summary"] == [
        {"phrase": "red bag", "count": 2, "best_score": 0.8},
        {"phrase": "helmet", "count": 0, "best_score": None},
    ]


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not an image", 400),
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


def test_confidence_must_be_in_range():
    assert post(make_image(), confidence="2").status_code == 422


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Find by text" in client.get("/").text


@pytest.mark.model
def test_finds_things_that_are_there_and_not_things_that_are_not():
    data = post((SAMPLES / "desk.jpg").read_bytes(), text="laptop, coffee cup, elephant", confidence="0.25").json()
    counts = {item["phrase"]: item["count"] for item in data["summary"]}
    assert counts["laptop"] >= 1 and counts["coffee cup"] >= 1 and counts["elephant"] == 0


@pytest.mark.model
def test_phrases_can_change_between_requests():
    photo = (SAMPLES / "desk.jpg").read_bytes()
    assert post(photo, text="laptop").json()["summary"][0]["count"] >= 1
    assert post(photo, text="pencil").json()["summary"][0]["phrase"] == "pencil"
