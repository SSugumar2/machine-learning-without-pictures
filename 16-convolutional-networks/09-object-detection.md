# Object detection

- **Category**: Convolutional networks
- **Graphs used**: boxes, given by their corner coordinates.
- **Prerequisites**: [A full CNN, traced end to end](07-a-full-cnn-traced-end-to-end.md)
- **Code file**: [09-object-detection.py](../code/16-convolutional-networks/09-object-detection.py)

## The idea in plain words

Classification says what is in an image. **Detection** says what is where: a **box** around each object, with a class and a score.

The main pieces:

- **Intersection over union**, IoU: how much two boxes overlap, from 0 to 1.
- **Non-maximum suppression**, NMS: a detector proposes many overlapping boxes for one object; NMS keeps the best and removes the others that overlap it too much.
- **Anchors:** preset boxes at many positions and sizes; the network learns small offsets from them.

The families of detectors:

- **R-CNN, Fast R-CNN, Faster R-CNN:** two stages. First propose regions that may hold objects, then classify each region. Accurate, slower.
- **YOLO** (you only look once) and **SSD** (single shot detector): one stage. Divide the image into a grid and predict boxes and classes for every cell at once. Fast.

## The example we will use

Boxes are written as (left, top, right, bottom).

- Box A: (0, 0, 4, 4)
- Box B: (2, 2, 6, 6)

Four detections of one cat, with scores:

1. (10, 10, 50, 50), score 0.9
2. (12, 12, 52, 52), score 0.8
3. (60, 60, 90, 90), score 0.75, a second cat
4. (15, 8, 48, 47), score 0.6

## The equation, piece by piece

```
IoU = area of overlap / area of union
union = area A + area B - overlap
```

NMS:

```
sort boxes by score, highest first
keep a box only if its IoU with every box already kept is below a limit, such as 0.5
```

Anchor offsets, with centres and sizes:

```
dx = (x - x_anchor) / w_anchor,   dy = (y - y_anchor) / h_anchor
dw = ln(w / w_anchor),            dh = ln(h / h_anchor)
```

## The derivation

Why offsets are divided by the anchor's size, and why sizes use logarithms: the same error in pixels matters more for a small box than a large one. Dividing by the anchor size makes the offsets comparable across sizes, and the log makes "twice as wide" and "half as wide" equally sized steps.

## Walkthrough with numbers

### IoU of A and B

- Overlap: the square from (2, 2) to (4, 4), area **4**.
- Union: 16 + 16 - 4 = **28**.
- IoU: **0.1429**.

Other cases: the same box gives **1**; a box inside A of a quarter of its area, **0.25**; boxes that do not touch, **0**.

### Non-maximum suppression

IoU of detection 1 with detections 2, 3 and 4: **0.822, 0 and 0.733**.

With a limit of 0.5:

1. Keep detection 1, score 0.9.
2. Detection 2 overlaps 1 by 0.822: remove.
3. Detection 3 does not overlap: keep, score 0.75.
4. Detection 4 overlaps 1 by 0.733: remove.

Kept: **0.9 and 0.75**: one box per cat.

### Anchors

An anchor with centre (32, 32), width 20 and height 40. The true box has centre (36, 30), width 25 and height 30.

Offsets to learn: dx **0.2**, dy **-0.05**, dw **0.2231**, dh **-0.2877**. Decoding them gives back **(36, 30, 25, 30)**.

### YOLO's grid

The first YOLO divided a 448 by 448 image into 7 by 7 cells of 64 pixels. An object whose centre is at (x 300, y 100) belongs to the cell in row **1** and column **4**, counting from 0. Each cell predicted 2 boxes of 5 numbers each, plus 20 class chances: the whole output was **1470** numbers.

## The code

```python
def iou(a, b):
    """Boxes as (x1, y1, x2, y2)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return inter / (area(a) + area(b) - inter)


def nms(boxes, limit):
    keep = []
    for b, s in sorted(boxes, key=lambda t: -t[1]):
        if all(iou(b, k) < limit for k, _ in keep):
            keep.append((b, s))
    return keep
```

`torchvision.ops.box_iou` and `torchvision.ops.nms` do the same in PyTorch, and `torchvision.models.detection` has Faster R-CNN and SSD. The Ultralytics package provides YOLO models. Not run here.

## What the sighted picture shows

A photo with coloured rectangles drawn around each object, each labelled with a class name and a score. Before NMS, a cluster of nearly identical rectangles surrounds each object; after, one remains.

## When it goes wrong

- **NMS limit too low:** close objects of the same class remove each other. Too high: duplicates remain.
- **Small objects.** They cover few cells of the final grid; detectors use features from several layers to help.
- **Box format confusion:** corners or centre and size, pixels or shares of the image size.
- **Measuring:** detection uses mean average precision at different IoU limits, not plain accuracy.

## The most important line

```python
if all(iou(b, k) < limit for k, _ in keep):
```

Keep a box only if no better box already covers the same object.

## Mental model to keep

### As a picture

Several people point at the same cat, each drawing a slightly different frame around it. NMS listens to the most confident person first, and ignores everyone whose frame mostly overlaps theirs. Someone pointing at a different cat is kept.

### As a rule, without a picture

IoU = overlap / union. NMS: sort by score, keep boxes that overlap kept boxes less than the limit. Anchors: learn offsets, divided by anchor size, log for widths. Two-stage: R-CNN family. One-stage: YOLO, SSD.

## If you get confused, explore it by touch

Cut two squares of card and lay them partly over each other. Feel the overlap, then the total area covered by both, and compare the two.

## Check yourself

1. What is the IoU of (0, 0, 2, 2) and (1, 0, 3, 2)?
2. Two boxes of the same cat overlap with IoU 0.8, and the limit is 0.5. What does NMS do?
3. Why are box widths learned as logarithms?

### Answers

1. Overlap 2, union 6: 0.333.
2. It keeps the higher-scoring one and removes the other.
3. So that growing and shrinking by the same factor are equal steps, and sizes are compared in ratio.

## Try next

- [Image segmentation](10-image-segmentation.md)
