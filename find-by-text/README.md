# Find by text

Type what to look for, such as `red bag, helmet`, and the app marks it in your photo. A normal YOLO model knows a fixed list of 80 things. This one compares the picture with your words, so there is no fixed list and no training.

![Screenshot](../docs/find-by-text.png)

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8204 and press **Desk sample**. The first run downloads about 285 MB: the YOLOE model (31 MB) and a text model (254 MB).

## How it works

1. Your text is split at the commas. Repeated things are removed. You can use up to 8 at a time.
2. The text model turns each phrase into a list of numbers that describes its meaning.
3. YOLOE does the same for areas of the picture. Where the two lists of numbers are close, it draws a box with a score.
4. The table shows how many were found for each phrase. A phrase with no match stays in the table with 0, so you see that it was checked.

## API

`POST /api/find` with `file`, `text` and `confidence` (0.05 to 0.95).

## Results

200 COCO val2017 photos with 1,377 labelled objects. For every photo the app is asked for things that are in it and for 2 things that are not.

| Lowest score | Precision | Recall | F1 | Boxes for things that are not there |
|---|---|---|---|---|
| 0.05 | 0.446 | 0.727 | 0.553 | 39 |
| 0.15 (default) | 0.619 | 0.667 | 0.642 | 13 |
| 0.20 | 0.673 | 0.646 | 0.660 | 8 |
| 0.30 | 0.733 | 0.597 | 0.658 | 8 |
| 0.50 | 0.804 | 0.497 | 0.615 | 3 |

One photo takes 31 ms on a Tesla T4.

## Limits

- **The score is not a probability.** Scores for open text are usually lower than for a normal YOLO model, so the default limit is 0.15. Raise it if you see wrong boxes, lower it if something is missed.
- The model can mark something similar when the thing itself is not in the photo.
- Short, simple English works best: "red bag", not "the bag that my friend was carrying".

## Samples

From Wikimedia Commons, made smaller. `desk.jpg` is "Laptop and coffee on a desk.jpg" by Lauren Mancke, CC0. `cafe-trike.jpg` is "Aq Kafe delivery trike Columbus Circle jeh.jpg" by Jim.henderson, CC0. `workers.jpg` is "Construction workers not wearing fall protection equipment.jpg" by NIOSH, public domain.
