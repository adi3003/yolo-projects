"""Fast tests use a stand-in for the model. Tests marked `model` run the real one."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main

client = TestClient(main.app)
SAMPLE = Path(__file__).parent / "samples" / "workers.jpg"

PERSON = [100, 100, 200, 400]
HELMET_ON_HEAD = [130, 95, 170, 130]
HELMET_IN_HAND = [180, 260, 215, 290]
VEST = [110, 160, 190, 270]


def thing(label, box):
    return {"label": label, "score": 0.9, "box": box}


def check(*objects, needed=("helmet", "vest")):
    return main.check_people([thing(*item) for item in objects], list(needed))


def test_person_with_everything_is_ok():
    person = check(("person", PERSON), ("hard hat", HELMET_ON_HEAD), ("safety vest", VEST))[0]
    assert (person["helmet"], person["vest"], person["status"]) == (True, True, "ok")


def test_missing_items_are_named():
    person = check(("person", PERSON), ("safety vest", VEST))[0]
    assert (person["missing"], person["status"]) == (["helmet"], "missing")


def test_helmet_in_the_hand_does_not_count():
    assert check(("person", PERSON), ("hard hat", HELMET_IN_HAND), needed=["helmet"])[0]["status"] == "missing"


def test_only_the_chosen_items_are_needed():
    assert check(("person", PERSON), ("hard hat", HELMET_ON_HEAD), needed=["helmet"])[0]["status"] == "ok"


def test_one_helmet_belongs_to_one_person():
    # The two boxes overlap. The helmet is above the head of the second person.
    people = check(("person", [100, 100, 200, 400]), ("person", [150, 100, 250, 400]), ("hard hat", [185, 95, 215, 130]), needed=["helmet"])
    assert [person["helmet"] for person in people] == [False, True]


def test_tiny_person_is_not_accused():
    assert check(("person", [10, 10, 30, 50]))[0]["status"] == "too small to check"


def test_helmet_without_a_person():
    assert check(("hard hat", HELMET_ON_HEAD)) == []


def test_choose_gear():
    assert main.choose_gear("vest, helmet") == ["helmet", "vest"]
    for bad in ("", "gloves"):
        with pytest.raises(ValueError):
            main.choose_gear(bad)


def make_image() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (400, 500), "white").save(output, "PNG")
    return output.getvalue()


def post(data: bytes, **form):
    return client.post("/api/check", files={"file": ("site.png", data)}, data=form)


def test_api_totals(monkeypatch):
    objects = [thing("person", PERSON), thing("person", [250, 100, 350, 400]), thing("hard hat", HELMET_ON_HEAD)]
    monkeypatch.setattr(main, "find_objects", lambda image, confidence: objects)
    data = post(make_image(), needed="helmet").json()
    assert (data["ok"], data["missing"]) == (1, 1)
    assert [item["label"] for item in data["gear"]] == ["hard hat"]


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not an image", 400),
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


def test_unknown_item_is_a_400():
    assert post(make_image(), needed="gloves").status_code == 400


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Safety gear check" in client.get("/").text


@pytest.mark.model
def test_sample_shows_a_worker_with_a_helmet():
    data = post(SAMPLE.read_bytes(), needed="helmet").json()
    assert len(data["people"]) >= 1
    assert data["people"][0]["helmet"] is True       # the large worker on the left
