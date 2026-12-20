# Image segmentation

- **Category**: Convolutional networks
- **Graphs used**: small grids, given row by row.
- **Prerequisites**: [Transposed convolution and upsampling](05-transposed-convolution-and-upsampling.md), [Object detection](09-object-detection.md)
- **Code file**: [10-image-segmentation.py](../code/16-convolutional-networks/10-image-segmentation.py)

## The idea in plain words

**Segmentation** gives a class to every pixel: which pixels are road, which are car, which are sky.

- **Semantic segmentation:** a class per pixel, without telling apart two objects of the same class.
- **Instance segmentation:** also separates each object: car 1, car 2.

Two famous designs:

- **U-Net:** an encoder shrinks the image into features, a decoder grows it back to full size, and **skip connections** carry fine detail from each encoder level straight to the matching decoder level. Drawn, it looks like the letter U.
- **Mask R-CNN:** Faster R-CNN, plus a small branch that predicts a pixel mask inside each detected box. It samples features inside boxes with **RoI Align**, which uses bilinear interpolation instead of rounding positions.

## The example we will use

A 4 by 4 true mask and a predicted mask, 1 for object, row by row:

- True: 0, 0, 1, 1; 0, 1, 1, 1; 0, 1, 1, 0; 0, 0, 0, 0
- Predicted: 0, 1, 1, 1; 0, 1, 1, 0; 0, 1, 1, 0; 0, 0, 0, 0

And a small U-Net on a 64 by 64 greyscale image.

## The equation, piece by piece

```
pixel accuracy = correct pixels / all pixels
IoU  = TP / (TP + FP + FN)
Dice = 2 TP / (2 TP + FP + FN)
```

TP, FP and FN count true positive, false positive and false negative pixels.

## The derivation

Dice and IoU are linked: Dice = 2 IoU / (1 + IoU). Both ignore true negatives, so a large background cannot hide a poor object mask, unlike pixel accuracy.

## Walkthrough with numbers

### The masks

- True positives: **6** pixels. False positives: **1**, at (1, 2). False negatives: **1**, at (2, 4).
- Pixel accuracy: **0.875**
- IoU: 6 / 8 = **0.75**
- Dice: 12 / 14 = **0.857**, also 2 times 0.75 / 1.75.

### A small U-Net

Down the left side of the U, each level halves the size and doubles the channels:

1. Size **64**, **16** channels
2. Size **32**, **32** channels
3. Size **16**, **64** channels

The bottom: size **8**, **128** channels.

Up the right side, each level doubles the size, and joins the matching left level's channels:

1. Size **16**: 64 up plus 64 skipped = **128** channels
2. Size **32**: 32 plus 32 = **64**
3. Size **64**: 16 plus 16 = **32**

A final 1 by 1 convolution gives one score per class for every pixel: 64 by 64 by the number of classes.

### RoI Align

A 3 by 4 feature grid, rows 1, 2, 3, 4; 5, 6, 7, 8; 9, 10, 11, 12. A box needs the value at row 1.5, column 2.25, counted from 0. Instead of rounding to a cell, blend the four nearest cells, 7, 8, 11 and 12, by distance: **9.25**.

## The code

```python
tp = int(((PRED == 1) & (TRUTH == 1)).sum())
fp = int(((PRED == 1) & (TRUTH == 0)).sum())
fn = int(((PRED == 0) & (TRUTH == 1)).sum())
```
 In PyTorch, `torchvision.models.segmentation` offers semantic segmentation models and `torchvision.models.detection.maskrcnn_resnet50_fpn` offers Mask R-CNN; `torchvision.ops.roi_align` does RoI Align. Not run here.

## What the sighted picture shows

A photo with every pixel tinted by its class: roads purple, cars blue, people red. For instance segmentation, each car has its own colour. The U-Net diagram is a U of boxes, with horizontal arrows across the U joining each left level to the right level at the same height.

## When it goes wrong

- **Thin structures** get lost when the grid is small; skip connections help.
- **Class imbalance:** background dominates. Use Dice or weighted losses.
- **Blurry edges** from upsampling.
- **Rounding** box positions to the feature grid misaligns masks; RoI Align fixes it.

## The most important line

```python
dice = 2 * tp / (2 * tp + fp + fn)
```

Score the object pixels, not the easy background.

## Mental model to keep

### As a picture

A colouring book. Classification names the picture. Detection draws boxes around things. Segmentation colours in every region, staying inside the lines. U-Net works like an artist who first steps back to see the whole scene, then leans in close again, keeping her earlier sketches beside her for the fine details.

### As a rule, without a picture

Class per pixel. U-Net: encoder down, decoder up, skips across. Mask R-CNN: detection plus a mask per box, with RoI Align. Measure with IoU and Dice.

## If you get confused, explore it by touch

Lay two 4 by 4 grids of coins, heads for object, for the true and predicted masks. Place one over the other and count where both are heads, where only the prediction is heads, and where only the truth is heads.

## Check yourself

1. An IoU of 0.5. What is the Dice score?
2. Why is pixel accuracy misleading for small objects?
3. What do U-Net's skip connections carry?

### Answers

1. 2 times 0.5 / 1.5 = 0.667.
2. The large background is easy to get right, which hides mistakes on the object.
3. Fine detail from the encoder to the decoder at the same size.

## Try next

- The next category: recurrent networks and sequences
