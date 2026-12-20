# Vision transformer

- **Category**: Transformers and language models
- **Graphs used**: a small grid, given row by row.
- **Prerequisites**: [The full transformer](04-the-full-transformer.md), [Images as grids of numbers](../16-convolutional-networks/01-images-as-grids-of-numbers.md)
- **Code file**: [12-vision-transformer.py](../code/18-transformers-and-language-models/12-vision-transformer.py)

## The idea in plain words

The **vision transformer**, ViT, uses a plain transformer encoder for images, with no convolutions. It treats an image as **a sentence of patches**:

1. Cut the image into small squares, **patches**, such as 16 by 16 pixels.
2. Flatten each patch into a list of numbers and project it with a learned table: each patch becomes a "word".
3. Add a **[CLS]** token at the front and a **position** vector to every token.
4. Run the transformer encoder. The final [CLS] vector feeds a classifier.

With enough training data, ViT matches or beats convolutional networks.

## The example we will use

A 4 by 4 greyscale image holding the numbers 0 to 15, row by row: 0, 1, 2, 3; 4, 5, 6, 7; 8, 9, 10, 11; 12, 13, 14, 15. Patches of 2 by 2.

A projection from 4 numbers to 2, row by row: 0.25, 0; 0.25, 0; 0.25, 1; 0.25, -1. The first output is the patch average; the second is the bottom-left minus the bottom-right pixel.

## The equation, piece by piece

```
number of patches = (image size / patch size)^2
numbers per patch = patch size^2 * channels
token = flattened patch @ projection
sequence = [CLS, token 1, ..., token N] + positions
```

## The derivation

Why patches: attention costs grow with the square of the sequence length. A 224 by 224 image has 50176 pixels; attention over every pixel would need about 2.5 billion scores per head. Patches of 16 by 16 shrink it to 196 tokens and 38809 scores.

## Walkthrough with numbers

### Patches

The four 2 by 2 patches, flattened:

- top left: **0, 1, 4, 5**
- top right: **2, 3, 6, 7**
- bottom left: **8, 9, 12, 13**
- bottom right: **10, 11, 14, 15**

### Projected

Each becomes 2 numbers: **2.5, -1**; **4.5, -1**; **10.5, -1**; **12.5, -1**. The first number is each patch's average brightness; the second shows the same left-to-right change everywhere.

### The sequence

With [CLS] at the front: **5** tokens. With positions added, the first two rows are **0, 0.1** for [CLS] and **2.6, -1** for the first patch.

### ViT-Base

- A 224 by 224 colour image with 16 by 16 patches: **196** patches of **768** numbers.
- The projection from 768 to 768: **590592** parameters.
- With [CLS]: **197** tokens, so **38809** attention scores per head.

## The code

```python
patches = [IMG[i:i + 2, j:j + 2].ravel() for i in (0, 2) for j in (0, 2)]
emb = np.array(patches) @ W
```

In PyTorch, `torchvision.models.vit_b_16(weights="IMAGENET1K_V1")`. In Hugging Face transformers, `ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")`. The patch projection is usually written as a convolution with kernel and stride equal to the patch size. Not run here.

## What the sighted picture shows

A photo cut by a grid into squares, the squares lifted out and laid in a row like words in a sentence, each with a number for its position, entering a transformer box.

## When it goes wrong

- **Small data sets.** ViT lacks the built-in assumptions of convolutions and needs much more data, or pretraining.
- **Image size changes** need the position vectors to be stretched.
- **Small patches** give long sequences and high cost.

## The most important line

```python
patches = [IMG[i:i + 2, j:j + 2].ravel() for i in (0, 2) for j in (0, 2)]
```

An image becomes a sentence of flattened squares.

## Mental model to keep

### As a picture

A jigsaw puzzle taken apart, with each piece numbered by where it came from. The pieces are laid in a row, and every piece looks at every other piece to work out what the picture shows.

### As a rule, without a picture

Patches, flatten, project, add [CLS] and positions, transformer encoder, classify from [CLS]. Patches: (size / patch)^2. Numbers per patch: patch^2 times channels.

## If you get confused, explore it by touch

Cut a square of paper into a 2 by 2 grid of pieces, numbering each on the back. Lay them in a row in numbered order: that row is the sequence a ViT reads.

## Check yourself

1. A 32 by 32 image with 4 by 4 patches. How many patches?
2. Numbers per patch for 4 by 4 colour patches?
3. Why does ViT use patches instead of single pixels?

### Answers

1. 64.
2. 48.
3. Attention over every pixel would be far too costly; patches make the sequence short.

## Try next

- The next category: models that create data
