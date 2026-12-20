# Explaining neural networks

- **Category**: Explaining models, AutoML and graph networks
- **Graphs used**: a 3 by 3 map, given row by row.
- **Prerequisites**: [SHAP](03-shap.md), [Backpropagation through one neuron](../14-backpropagation/01-backpropagation-through-one-neuron.md), [Convolution](../16-convolutional-networks/02-convolution.md)
- **Code file**: [04-explaining-neural-networks.py](../code/22-explaining-models-automl-and-graph-networks/04-explaining-neural-networks.py)

## The idea in plain words

Neural networks are differentiable, so their slopes can explain them.

- **Saliency:** the slope of the output with respect to each input. Large means a small change there would change the answer a lot.
- **Gradient times input:** saliency multiplied by the input's value.
- **Integrated gradients:** average the slope along a straight path from a baseline, such as all zeros, to the input, then multiply by the input's distance from the baseline. Its shares add up exactly to f(input) - f(baseline).
- **Grad-CAM:** for image networks. Weight each feature map of the last convolution layer by the average slope of the class score with respect to it, add them up, and keep the positive part. The result is a coarse map of where the network looked.

## The example we will use

### A small network

Two inputs, two hidden ReLU units, one output.

- Hidden 1 = relu(x1 - x2 - 1.5)
- Hidden 2 = relu(0.5 x1 + 2 x2)
- Output = hidden 1 + 0.5 times hidden 2

The input **(3, 0.5)**, with baseline (0, 0).

### Grad-CAM

Two 3 by 3 feature maps.

- Map 1, row by row: 1, 0, 0; 2, 1, 0; 0, 0, 0.
- Map 2: 0, 0, 1; 0, 1, 2; 0, 1, 1.

The class score is 0.8 times the average of map 1 minus 0.3 times the average of map 2.

## The equation, piece by piece

```
saliency_i = d output / d x_i
integrated gradient_i = (x_i - baseline_i) * average over the path of d output / d x_i
Grad-CAM weight_k = average over cells of d score / d A_k
Grad-CAM map = relu( sum over k of weight_k * A_k )
```

## The derivation

Why integrated gradients add up: along the path x(t) = t times x, the chain rule gives d f / d t = sum over i of (d f / d x_i) times x_i. Adding these up from t = 0 to 1 gives f(x) - f(0), and each term of the sum is one input's share.

Why gradient times input can be wrong: it uses only the slope at the input. If a ReLU switches on partway along the path, the slope there does not represent the whole journey.

## Walkthrough with numbers

### The network

Hidden values **2.5, 2.5**, output **2.25**. At the baseline the output is 0.

### Saliency

Slopes **1.25** and **0**, confirmed by the nudge test. x2's slope is 0 because its effects through the two hidden units cancel: -1 through hidden 1, +0.5 times 2 through hidden 2.

### Gradient times input

**3.75** and **0**, adding to 3.75. But the output only rose by 2.25: this overclaims.

### Integrated gradients

Hidden unit 1 only switches on after **0.6** of the path. Integrated gradients: **1.95** and **0.3**, adding to exactly **2.25**. x2 does get some credit, from the part of the path where only hidden 2 was on.

### Grad-CAM

- Class score: **0.1556**.
- Weights: **0.0889** for map 1, **-0.0333** for map 2.
- The map, row by row: **0.089, 0, 0; 0.178, 0.056, 0; 0, 0, 0**.
- Scaled so the largest is 1: **0.5, 0, 0; 1, 0.312, 0; 0, 0, 0**.

The network "looked" at the left side of the middle row.

## The code

```python
def grad(x):
    h = W1 @ x + b1
    return (w2 * (h > 0)) @ W1
```

In PyTorch, the Captum library offers `Saliency`, `IntegratedGradients` and `LayerGradCam`. Not run here.

## What the sighted picture shows

A photo with a coloured heat map laid over it, bright on the parts the network used, such as a dog's face for the class "dog". Saliency maps look like speckled outlines of the object.

## When it goes wrong

- **Saliency is noisy** and only local.
- **The baseline** for integrated gradients changes the answer: black, blurred or random images each give different maps.
- **Grad-CAM is coarse**, the size of the last feature map.
- A convincing map does not prove the network reasons correctly.

## The most important line

```python
ig += grad(x * k / steps)
```

Collect the slope all the way along the path, not just at the end.

## Mental model to keep

### As a picture

Turning up a dimmer switch from off to full and noting, at every moment, how much each light adds to the brightness. Adding those up gives each light's real share, even for a light that only came on halfway.

### As a rule, without a picture

Saliency = slope. Integrated gradients = input times average slope along the path; adds up to f(x) - f(baseline). Grad-CAM = relu(sum of average slope times feature map).

## If you get confused, explore it by touch

Slowly push a heavy door open with two hands. One hand only starts helping halfway. Its share of the work is what it did from then on, not how hard it pushed at the end.

## Check yourself

1. Along a path, the slope is 0.5 for half the way and 1 for the rest. The input moves from 0 to 3. What is the integrated gradient?
2. Saliency 2 at an input of 3. What is gradient times input?
3. Why keep only the positive part in Grad-CAM?

### Answers

1. 3 times 0.75 = 2.25. Check: (0.5 + 1) / 2 = 0.75.
2. 6.
3. To show the regions that raise the class score.

## Try next

- [AutoML](05-automl.md)
