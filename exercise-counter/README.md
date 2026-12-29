# Exercise counter

Counts squats, push-ups and bicep curls in a short video by measuring the angle of the knee or the elbow. The page shows the video with the body lines, a chart of the angle over time, and a table with every rep. Click the chart to jump to that moment in the video.

![Screenshot](../docs/exercise-counter.png)

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8203 and press **Try squat sample**.

## How it works

1. **Find the body.** YOLO26n-pose returns 17 body points for each person. The largest person in the picture is used.
2. **Measure one angle.** For squats it is hip, knee, ankle. For push-ups and curls it is shoulder, elbow, wrist. A straight leg or arm is 180 degrees.
3. **Choose a side.** The app measures the side of the body that the camera sees best, and keeps that side for the whole video.
4. **Clean the angles.** Short gaps are filled with a straight line. Then each value becomes the middle one of 5 frames, which removes single bad frames.
5. **Count.** One rep is straight, then bent, then straight again.

| Exercise | Bent below | Straight above |
|---|---|---|
| Squat | 120° | 155° |
| Push-up | 110° | 135° |
| Bicep curl | 70° | 140° |

**Why two limits?** With only one, an angle that shakes around it would be counted many times. You can change both on the page, for example to count only deep squats.

## API

`POST /api/count` with `file`, `exercise` (`squat`, `push-up`, `bicep-curl`) and, if you like, `bent` and `straight` in degrees.

## Results

Three videos, each also mirrored and played backwards, with the reps counted by eye.

| Exercise | Reps | As it is | Mirrored | Backwards |
|---|---|---|---|---|
| Squat | 2 | 2 | 2 | 2 |
| Push-up | 3 | 3 | 3 | 3 |
| Bicep curl | 2 | 2 | 2 | 2 |

## Limits

- One person, filmed from the side, with the whole body in view. If the joints are clear in less than half of the frames, the app says so and does not guess.
- The angle is measured in a flat picture. When the arm or leg points at the camera, the angle looks wrong.
- It counts reps. It does not judge if the exercise is done safely.
- The limits were chosen by hand for clear, full reps. The sample videos were known at that time, so a good score on them does not prove that the app works on every video.

## Samples

Short cuts from exercise videos by the US Centers for Disease Control and Prevention (public domain), from Wikimedia Commons: "Muscle Strengthening at Home" Half squat, Push-ups and Bicep Curls. Changed: cut, cropped, 15 frames per second, no sound.
