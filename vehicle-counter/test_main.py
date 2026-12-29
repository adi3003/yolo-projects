"""Fast tests use a stand-in tracker. Tests marked `model` run the real one on the sample."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)
SAMPLE = Path(__file__).parent / "samples" / "cars.webm"
START, END = (0, 50), (100, 50)      # a flat line, drawn left to right


def crossings(paths, start=START, end=END):
    """Move vehicles along the given paths and return the directions that were counted."""
    counter = main.LineCounter(start, end, margin=2)
    for vehicle_id, points in enumerate(paths):
        for second, point in enumerate(points):
            counter.update(vehicle_id, "car", point, second)
    return [event["direction"] for event in counter.events]


def test_down_is_in_and_up_is_out():
    assert crossings([[(50, 20), (50, 80)]]) == ["in"]
    assert crossings([[(50, 80), (50, 20)]]) == ["out"]


def test_swapping_the_ends_swaps_in_and_out():
    assert crossings([[(50, 20), (50, 80)]], start=END, end=START) == ["out"]


def test_no_count_without_a_crossing():
    assert crossings([[(50, 10), (50, 20), (50, 45)]]) == []
    assert crossings([[(50, 60)]]) == []


def test_shaking_box_on_the_line_is_counted_once():
    points = [(50, 30), (50, 49), (50, 51), (50, 49.5), (50, 50.5), (50, 49), (50, 70)]
    assert crossings([points]) == ["in"]


def test_going_around_the_end_is_not_counted():
    assert crossings([[(130, 20), (130, 80)]]) == []


def test_u_turn_counts_once_each_way():
    assert crossings([[(50, 20), (50, 80), (50, 20)]]) == ["in", "out"]


def test_steep_line():
    # Drawn from top to bottom, the right-hand side is the left of the picture.
    assert crossings([[(80, 50), (20, 50)]], start=(50, 0), end=(50, 100)) == ["in"]


def test_table_and_csv():
    events = [
        {"time_seconds": 1.0, "vehicle_id": 1, "type": "car", "direction": "in"},
        {"time_seconds": 2.5, "vehicle_id": 2, "type": "bus", "direction": "out"},
        {"time_seconds": 3.0, "vehicle_id": 3, "type": "car", "direction": "in"},
    ]
    assert main.count_by_type(events) == [{"type": "bus", "in": 0, "out": 1}, {"type": "car", "in": 2, "out": 0}]
    assert main.events_to_csv(events).splitlines()[:2] == ["time_seconds,vehicle_id,type,direction", "1.0,1,car,in"]


def test_output_size_is_small_and_even():
    assert main.output_size(3840, 2160) == (960, 540)
    assert main.output_size(321, 241) == (320, 240)


def fake_tracker(path, step):
    """Two vehicles on blank frames: number 1 drives down, number 2 drives up."""
    for i in range(20):
        y = 30 + i * 20
        boxes = {1: y, 2: 432 - y}
        objects = [{"id": key, "label": "car", "box": [100 * key, top - 20, 100 * key + 60, top + 20]} for key, top in boxes.items()]
        yield np.zeros((432, 768, 3), np.uint8), objects


def post(data: bytes, **form):
    return client.post("/api/count", files={"file": ("road.mp4", data)}, data=form)


def test_api_counts_and_returns_a_video(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "track_vehicles", fake_tracker)
    data = post(SAMPLE.read_bytes()).json()
    assert (data["in"], data["out"]) == (1, 1)
    assert data["csv"].count("\n") == 3          # heading and two crossings
    saved = tmp_path / "result.webm"
    saved.write_bytes(client.get(data["video_url"]).content)
    video = cv2.VideoCapture(str(saved))
    frames = 0
    while video.read()[0]:
        frames += 1
    video.release()
    assert frames == 20


def test_sample_video_details():
    info = main.video_info(SAMPLE)
    assert (info["width"], info["height"], info["step"], info["frames"]) == (768, 432, 1, 377)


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


def test_too_short_line_is_refused():
    assert post(SAMPLE.read_bytes(), x1=0.5, y1=0.5, x2=0.5, y2=0.5).status_code == 400


def test_second_video_must_wait():
    with main.busy:
        assert post(SAMPLE.read_bytes()).status_code == 409


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Vehicle counter" in client.get("/").text


@pytest.mark.model
def test_sample_has_two_cars_each_way():
    data = post(SAMPLE.read_bytes()).json()
    assert (data["in"], data["out"]) == (2, 2)
