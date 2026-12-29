# Safety gear check

Choose a work site photo and see who is wearing a helmet and a safety vest, and who is not. Every person gets a frame and a line in the table.

![Screenshot](../docs/safety-gear-check.png)

**This is a helper, not a safety system.** A person should make the final check.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8208 and press **Try workers sample**. The first run downloads about 285 MB: the YOLOE model (31 MB) and a text model (254 MB).

## How it works

1. **Find three things from words.** The model gets the words "person", "hard hat" and "safety vest". It was not trained for this job; it compares picture areas with the words.
2. **Match gear to people.** Finding a helmet somewhere in the photo is not enough. A helmet counts only when its middle is in the top part of a person's box, and a vest only when it is around the body. A helmet in the hand or on a table does not count.
3. **One item, one person.** When two people overlap, the closer one gets the item.
4. **Say when it cannot know.** On a person smaller than 60 pixels a helmet is only a few dots, so the app says "too small to check" and does not raise a false alarm.

## API

`POST /api/check` with `file`, `needed` (`helmet`, `vest` or both) and `confidence`.

## Results

200 validation photos of Construction-PPE with 481 labelled people, at the default score of 0.1. 458 people were found.

| | Right answers | "Missing" warnings that are right | Missing gear that was noticed |
|---|---|---|---|
| Helmet | 84.2% | 71.6% | 93.5% |
| Vest | 63.7% | 41.7% | 99.1% |

It rarely stays silent when something is missing, but it warns too often, mostly about vests. That is the price of a model that never saw labelled work site photos.

## Limits

- The model learned from general pictures, not from work sites. A model trained on labelled work site photos would do better.
- A vest that is hidden by a tool or by another person counts as missing.
- Caps and hoods can look like helmets, and any bright jacket can look like a vest.
- One photo shows one moment.

## Sample

`workers.jpg` is "Construction workers not wearing fall protection equipment.jpg" by NIOSH (US National Institute for Occupational Safety and Health), public domain, from Wikimedia Commons, made smaller.
