# Privacy blur

Hide people, vehicles or screens in a photo before you share it. The app hides the outline of each person, not a big box, so the rest of the photo stays useful. Click a person to show them again, for example yourself.

![Screenshot](../docs/privacy-blur.png)

The photo never leaves your computer.

## Run it

```
pip install -r ../requirements.txt
python main.py
```

Open http://127.0.0.1:8207 and press **Try cyclists sample**.

## How it works

1. **Find the outlines.** YOLO26n-seg returns the outline of each object, not only a box.
2. **Make it a little larger.** The hidden area grows by 3% of the object size, so hair and fingers are covered too.
3. **Cover it.** You can choose:
   - **Large pixels:** the area is shrunk to about 10 blocks and enlarged again.
   - **Blur:** a very strong blur that grows with the size of the object.
   - **Solid grey:** nothing of the original is left. This is the safest one.
4. **Save a new JPEG.** The new file has no hidden photo details, such as the GPS position or the phone model.

The score limit is low (0.2) on purpose. Hiding one thing too many is better than missing a person.

## API

`POST /api/hide` with `file`, `kinds` (`person`, `vehicle`, `screen`, separated by commas), `style` (`pixels`, `blur`, `solid`), `keep` (numbers of objects that stay visible) and `confidence`.

## Results

200 COCO val2017 photos with 815 labelled people:

| Size of the person in the photo | People | Hidden |
|---|---|---|
| Large (over 96 px) | 290 | 95.5% |
| Medium (32 to 96 px) | 273 | 74.7% |
| Small (under 32 px) | 252 | 31.7% |

Precision is 0.804. One photo takes 62 ms on a Tesla T4. Small people in the background are often missed, so look at the result before you share it.

## Limits

- **Always look at the result before you share it.** The model can miss someone, mostly small or half-hidden people.
- Pixels and blur can sometimes be partly reversed by software. Use solid grey when it matters.
- People can be recognised from more than their body: a house number, a name on a shirt, a reflection.
- Number plates are hidden only together with the whole vehicle.

## Samples

From Wikimedia Commons, made smaller. `cyclists.jpg` is "Atop berm in 2015 Tour de SI jeh.jpg" by Jim.henderson, CC0. `workers.jpg` is "Construction workers not wearing fall protection equipment.jpg" by NIOSH, public domain.
