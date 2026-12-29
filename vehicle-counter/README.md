# Vehicle counter

Choose a short road video, draw a line, and count the vehicles that cross it in each direction. You get the totals, a table per vehicle type, a CSV with the time of every crossing, and a video with the boxes and running totals.

![Screenshot](../docs/vehicle-counter.png)

It counts bicycles, cars, motorcycles, buses and trucks.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8202, press **Try sample video**, then **Count vehicles**.

## How it works

1. **Find and follow.** YOLO26n finds the vehicles in each frame. ByteTrack gives each one a number that stays the same from frame to frame.
2. **Which side?** For the middle of each box, the cross product gives the distance to the line, with a plus or minus sign. The sign tells the side.
3. **Count.** A vehicle is counted when its side changes and its path really crosses the line, not just goes around the end of it. Standing at the start of the line and looking at its end, "in" is the right-hand side. The arrow on the page shows it.
4. **No double counts.** Boxes shake a little. Very close to the line (1% of the picture height) the app waits until the vehicle is clearly on one side.

The video is read at about 15 frames per second. That is enough to follow a car and halves the work for normal videos.

## API

`POST /api/count` with `file` and the two ends of the line `x1`, `y1`, `x2`, `y2` as shares of the picture from 0 to 1.

## Results

Two videos, each also mirrored and played backwards, with the crossings counted by eye. On a Tesla T4 the app takes about two thirds of the length of the video.

| Video | As it is | Mirrored | Backwards |
|---|---|---|---|
| cars (30 s): 2 in, 2 out | right | right | right |
| road with a cyclist (54 s): 2 out | right | right | right |

A model size and picture size were compared on the first video, and YOLO26s at 640 was the only choice that counted it correctly. So that video is not an independent test.

## Limits

- Videos up to 60 seconds and 15 MB.
- If a vehicle is hidden for long, the tracker gives it a new number. If that happens exactly on the line, the crossing can be missed. Put the line where vehicles are easy to see.
- The camera must not move.
- Six short videos are a small test. Check a video from your own camera before you trust the numbers.

## Sample

`cars.webm` is `car-detection.mp4` from [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0. Changed: converted to WebM.
