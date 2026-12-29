"""Fast tests use a stand-in tracker. Tests marked `model` run the real one on the sample."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)
SAMPLE = Path(__file__).parent / "samples" / "people.webm"
SQUARE = [(10, 10), (90, 10), (90, 90), (10, 90)]
L_SHAPE = [(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)]
IN, OUT = (50, 50), (200, 200)


def follow(path, step=1.0):
    """Send one person through the points, one point per step, and return the timer."""
    timer = main.ZoneTimer(SQUARE)
    for i, point in enumerate(path):
        timer.update(i * step, {1: point} if point else {})
    return timer


@pytest.mark.parametrize("point, corners, expected", [
    ((50, 50), SQUARE, True),
    ((5, 50), SQUARE, False),
    ((50, 95), SQUARE, False),
    ((20, 80), L_SHAPE, True),
    ((80, 80), L_SHAPE, False),      # inside the outer box, but not inside the L
])
def test_is_inside(point, corners, expected):
    assert main.is_inside(point, corners) is expected
    assert main.is_inside(point, corners[::-1]) is expected      # the drawing direction does not matter


def test_one_visit_is_timed():
    visits = follow([OUT, IN, IN, IN, IN, OUT, OUT, OUT]).visits(limit=5)
    assert visits == [{"person": 1, "came": 1, "left": 4, "seconds": 3, "long": False}]


def test_long_stay_is_marked():
    assert follow([IN] * 7).visits(limit=5)[0]["long"] is True


def test_a_short_miss_does_not_split_a_visit():
    assert len(follow([IN] * 4 + [None] + [IN] * 4, step=0.5).visits(5)) == 1


def test_coming_back_later_is_a_new_visit():
    assert len(follow([IN, IN, OUT, OUT, OUT, IN, IN]).visits(5)) == 2


def test_flicker_is_ignored():
    assert follow([OUT, IN, OUT, OUT, OUT], step=0.7).visits(5) == []


def test_peak_counts_people_at_the_same_time():
    timer = main.ZoneTimer(SQUARE)
    timer.update(0, {1: IN, 2: IN, 3: OUT})
    timer.update(1, {1: IN})
    assert timer.peak == 2


def test_read_zone():
    assert main.read_zone("0,50 100,50 100,100") == [(0, 50), (100, 50), (100, 100)]


@pytest.mark.parametrize("text", ["", "0,0 100,0", "a,b c,d e,f", "0,0 100,0 200,50", "1 2 3", "1,2,3 1,2,3 1,2,3", "nan,1 2,2 3,3", " ".join(["1,1"] * 13)])
def test_bad_zone_is_refused(text):
    with pytest.raises(ValueError):
        main.read_zone(text)


def test_heat_picture_is_strongest_where_people_stood():
    spots = np.zeros((100, 200), np.float32)
    spots[50, 40] = 10
    picture = main.heat_picture(np.full((100, 200, 3), 255, np.uint8), spots).astype(int)
    assert picture[50, 40, 0] < 100 and picture[50, 190, 0] == 255


def fake_tracker(path, step):
    """Two people on blank frames: number 1 stays inside for 40 frames, number 2 stands outside."""
    for _ in range(40):
        yield np.zeros((432, 768, 3), np.uint8), [{"id": 1, "box": [300, 200, 360, 400]}, {"id": 2, "box": [600, 100, 640, 200]}]


def post(data: bytes, **form):
    return client.post("/api/watch", files={"file": ("room.mp4", data)}, data=form)


def test_api_returns_visits_video_and_heat_picture(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "track_people", fake_tracker)
    data = post(SAMPLE.read_bytes(), zone="0,60 100,60 100,100 0,100", limit=3).json()
    assert (data["count"], data["peak"], data["long_visits"]) == (1, 1, 1)
    assert data["visits"][0]["seconds"] == pytest.approx(39 / 12, abs=0.1)
    assert data["csv"].startswith("person,came,left,seconds,long\n1,")
    saved = tmp_path / "result.webm"
    saved.write_bytes(client.get(data["video_url"]).content)
    video = cv2.VideoCapture(str(saved))
    assert video.read()[1].shape == (432, 768, 3)
    video.release()
    heat = np.frombuffer(client.get(data["heat_url"]).content, np.uint8)
    assert cv2.imdecode(heat, cv2.IMREAD_COLOR).shape == (432, 768, 3)


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not a video", 400),
    (b"\0\0\0\x18ftypmp42" + b"\0" * 200, 400),       # right first bytes, broken file
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


def test_bad_zone_and_busy():
    assert post(SAMPLE.read_bytes(), zone="1,1").status_code == 400
    with main.busy:
        assert post(SAMPLE.read_bytes()).status_code == 409


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Zone monitor" in client.get("/").text


@pytest.mark.model
def test_sample_has_seven_people_and_three_at_once():
    data = post(SAMPLE.read_bytes(), zone="0,45 100,45 100,100 0,100").json()
    assert data["count"] == 7
    assert data["peak"] == 3
