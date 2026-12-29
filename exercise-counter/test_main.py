"""Fast tests use a drawn body. Tests marked `model` run the real pose model on the samples."""
import math
from pathlib import Path

import cv2
import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)
SAMPLES = Path(__file__).parent / "samples"


def leg_pose(angle: float, left_score=0.9, right_score=0.5) -> list:
    """A body where only the legs matter: hip above the knee, ankle placed to give the wanted angle."""
    pose = [[50.0, 50.0, 0.0] for _ in range(17)]
    turn = math.radians(angle)
    for (hip, knee, ankle), score in ((main.LEG["left"], left_score), (main.LEG["right"], right_score)):
        pose[hip] = [100, 60, score]
        pose[knee] = [100, 100, score]
        pose[ankle] = [100 + 40 * math.sin(turn), 100 - 40 * math.cos(turn), score]
    return pose


def wave(reps: int, low=80, high=175, frames=20) -> list[float]:
    """An angle that goes from straight to bent and back, like a real set."""
    middle, half = (high + low) / 2, (high - low) / 2
    return [middle + half * math.cos(2 * math.pi * i / frames) for i in range(reps * frames + 1)]


@pytest.mark.parametrize("a, b, c, expected", [
    ((0, 0), (0, 10), (0, 20), 180),
    ((0, 0), (0, 10), (10, 10), 90),
    ((0, 0), (0, 10), (-10, 10), 90),
    ((0, 0), (0, 10), (0, 0), 0),
])
def test_joint_angle(a, b, c, expected):
    assert main.joint_angle(a, b, c) == pytest.approx(expected)


@pytest.mark.parametrize("reps", [0, 1, 3, 12])
def test_counts_every_full_rep(reps):
    assert len(main.count_reps(wave(reps), bent=110, straight=155)) == reps


def test_half_rep_is_not_counted():
    assert main.count_reps(wave(2, low=125), bent=110, straight=155) == []


def test_unfinished_last_rep_is_not_counted():
    angles = wave(3)[:-10]           # stops at the bottom of the third rep
    assert len(main.count_reps(angles, bent=110, straight=155)) == 2


def test_starting_at_the_bottom_is_not_a_rep():
    angles = wave(2)[10:]            # starts bent, so only the second rep is complete
    assert len(main.count_reps(angles, bent=110, straight=155)) == 1


def test_shaking_near_one_limit_counts_once():
    angles = [170, 112, 108, 112, 108, 112, 108, 150, 157, 153, 157, 153, 170]
    assert len(main.count_reps(angles, bent=110, straight=155)) == 1


def test_lowest_point_is_the_deepest_frame():
    assert main.count_reps([170, 100, 80, 95, 170], bent=110, straight=155) == [{"start": 0, "lowest": 2, "end": 4}]


def test_clean_angles_fills_gaps_and_removes_a_spike():
    assert main.clean_angles([None, 100, None, 100, 20, 100, 100, None]) == [100] * 8


def test_unclear_joints_are_ignored():
    poses = [leg_pose(90), None, leg_pose(90, left_score=0.1)]
    assert main.side_angles(poses, main.LEG["left"]) == [pytest.approx(90), None, None]


def test_picks_the_side_the_camera_sees_best():
    assert main.pick_side([leg_pose(90)], main.LEG)[0] == "left"
    assert main.pick_side([leg_pose(90, left_score=0.4, right_score=0.8)], main.LEG)[0] == "right"


def test_output_size():
    assert main.output_size(100, 216) == (296, 640)
    assert main.output_size(1920, 1080) == (960, 540)


def post(data: bytes, **form):
    return client.post("/api/count", files={"file": ("squat.webm", data)}, data=form)


def test_api_counts_and_returns_a_video(monkeypatch, tmp_path):
    poses = iter([leg_pose(angle) for angle in wave(4, frames=50)] + [leg_pose(175)] * 200)
    monkeypatch.setattr(main, "find_pose", lambda frame: next(poses))
    data = post((SAMPLES / "squat.webm").read_bytes(), exercise="squat").json()
    assert data["reps"] == len(data["rep_list"]) == 4
    assert data["joint"] == "left knee"
    assert data["seen_percent"] == 100
    assert data["rep_list"][0]["lowest_angle"] == pytest.approx(80, abs=3)
    saved = tmp_path / "result.webm"
    saved.write_bytes(client.get(data["video_url"]).content)
    video = cv2.VideoCapture(str(saved))
    assert video.read()[1].shape == (480, 640, 3)
    video.release()


def test_no_person_gives_a_helpful_error(monkeypatch):
    monkeypatch.setattr(main, "find_pose", lambda frame: None)
    reply = post((SAMPLES / "bicep-curl.webm").read_bytes(), exercise="bicep-curl")
    assert reply.status_code == 422
    assert "elbow" in reply.json()["detail"]


@pytest.mark.parametrize("data, status", [
    (b"", 400),
    (b"this is not a video", 400),
    (b"\x1aE\xdf\xa3" + b"\0" * 200, 400),            # right first bytes, broken file
    (b"x" * (main.MAX_BYTES + 1), 413),
])
def test_bad_files_get_a_clear_error(data, status):
    reply = post(data)
    assert reply.status_code == status
    assert isinstance(reply.json()["detail"], str)


def test_bad_settings_are_refused():
    data = (SAMPLES / "squat.webm").read_bytes()
    assert post(data, exercise="dancing").status_code == 400
    assert post(data, exercise="squat", bent=150, straight=155).status_code == 400


def test_page_and_health():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "Exercise counter" in client.get("/").text
    assert [item["id"] for item in client.get("/api/exercises").json()] == ["squat", "push-up", "bicep-curl"]


@pytest.mark.model
@pytest.mark.parametrize("exercise, reps", [("squat", 2), ("push-up", 3), ("bicep-curl", 2)])
def test_samples_have_the_right_number_of_reps(exercise, reps):
    data = post((SAMPLES / f"{exercise}.webm").read_bytes(), exercise=exercise).json()
    assert data["reps"] == reps
