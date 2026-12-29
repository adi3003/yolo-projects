# Zone monitor

Mark an area in a short video and see how many people came in, how long each one stayed, and where they stood. Useful for questions like "how long do people look at this shelf?" or "does anyone walk behind this barrier?".

![Screenshot](../docs/zone-monitor.png)

You get a table of visits, a CSV, a marked video and a heat picture.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8206, press **Try sample video**, then **Watch the area**. To mark another area, press **Draw a new area** and click its corners in the picture.

## How it works

1. **Find and follow.** YOLO26n finds the people and ByteTrack gives each one a number that stays the same.
2. **Use the feet.** The app looks at the middle of the bottom edge of each box. The feet show where a person stands on the floor; the head can be far above the marked area.
3. **Inside or outside?** Draw a line from the point to the right. If it crosses the border an odd number of times, the point is inside. This works for any shape.
4. **Time the visit.** The clock starts when the feet come in. The model may miss a person for a moment, so a gap of up to 1 second does not end the visit. A stay under half a second is ignored as a flicker.
5. **Heat picture.** Every frame adds one dot at each person's feet. The dots are blurred and painted over the first frame.

## API

`POST /api/watch` with `file`, `zone` (corners in percent, for example `0,45 100,45 100,100 0,100`) and `limit` (mark stays longer than this many seconds).

## Results

The sample video (50 s), with the visits counted by eye:

| Video | Area | Visits, right answer | Visits, app | Most people at once |
|---|---|---|---|---|
| as it is | floor | 7 | 7 | 3 (right) |
| as it is | left side | 4 | 4 | not counted by eye |
| mirrored | floor | 7 | 7 | 3 (right) |
| mirrored | right side | 4 | 4 | not counted by eye |
| backwards | floor | 7 | 7 | 3 (right) |

This is one video in several forms, so it is a small test. Try it on your own camera before you trust it.

## Limits

- It does not know who a person is. If someone leaves the picture and comes back, that is a new number and a new visit.
- When two people cross, the tracker can lose one of them and start a new number. Then one long visit becomes two short ones.
- If the feet are hidden, for example behind a counter, the point is wrong.
- Videos up to 60 seconds and 15 MB, from a camera that does not move.
- Tell people when you record them, and follow the privacy law of your country.

## Sample

`people.webm` is `people-detection.mp4` from [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0. Changed: converted to WebM.
