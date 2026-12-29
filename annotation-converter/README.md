# Annotation converter

Training data for object detection comes in different formats. This app converts labels between **YOLO**, **Pascal VOC** and **COCO**, and tells you which labels are broken before you spend hours on training.

![Screenshot](../docs/annotation-converter.png)

Upload a ZIP with labels (and images, if you have them). The app finds the format by itself and gives you a new ZIP, with a `report.csv` that lists every problem.

## Run it

This project needs no YOLO model and no PyTorch:

```
pip install -r ../requirements-test.txt
python main.py
```

Open http://127.0.0.1:8205 and press **Try YOLO with mistakes**. That sample has 5 mistakes planted in it.

## The three formats

| | One file per | A box is |
|---|---|---|
| YOLO | image (`.txt`) | centre, width and height, as shares of the image from 0 to 1 |
| Pascal VOC | image (`.xml`) | left, top, right, bottom, in whole pixels |
| COCO | data set (`.json`) | left, top, width and height, in pixels |

Every format is first read into the same simple shape (left, top, right, bottom in pixels) and then written in the new format. So there are 3 readers and 3 writers, not one converter for each pair.

## What it checks

| Problem | What happens |
|---|---|
| Box partly outside the image | cut to the image edge |
| Box fully outside, or with zero size | left out |
| Class that is not in the class list | left out |
| Line that is not a box, or a value that is not a number | left out |
| Image size not known, or the same image name twice | the image is left out |
| COCO "crowd" area (a group, not one object) | left out |

## API

`POST /api/convert` with `file`, `target` (`yolo`, `voc`, `coco`) and, for YOLO labels without images, `width` and `height`.

## Results

COCO128 (929 boxes) converted to another format and back:

| Way | Boxes after | Largest change of a box edge |
|---|---|---|
| YOLO, COCO, YOLO | 929 | 0.0% of the image |
| YOLO, Pascal VOC, YOLO | 929 | 0.385% of the image |
| YOLO, COCO, Pascal VOC, YOLO | 929 | 0.385% of the image |

The small change comes from Pascal VOC, which stores whole pixels. The app also reported 2 label files in COCO128 that have no image.

## Limits

- Only boxes. Outlines (segmentation), body points and rotated boxes are not converted.
- Pascal VOC stores whole pixels, so a box can move by up to one pixel.
- YOLO labels do not store the image size. Put the images in the ZIP, or type one size for all of them on the page.
- The ZIP can be up to 15 MB, and up to 200 MB when unpacked. For a large data set, zip the labels without the images.
- The ZIP is read in memory and never unpacked to disk, so a harmful path inside it cannot overwrite your files.

## Samples

`yolo-with-mistakes.zip`, `voc.zip` and `coco.zip` are made by `make_samples.py`: drawn circles, squares and triangles, no real photos.
