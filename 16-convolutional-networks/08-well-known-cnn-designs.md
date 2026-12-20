# Well-known CNN designs

- **Category**: Convolutional networks
- **Graphs used**: none. Networks are given as lists of layers.
- **Prerequisites**: [A full CNN, traced end to end](07-a-full-cnn-traced-end-to-end.md), [Types of convolution](06-types-of-convolution.md), [Skip connections](../15-training-deep-networks-well/06-skip-connections.md)
- **Code file**: [08-well-known-cnn-designs.py](../code/16-convolutional-networks/08-well-known-cnn-designs.py)

## The idea in plain words

Each famous design added one important idea:

- **LeNet-5** (1998): convolution, pooling, dense layers, for digits.
- **AlexNet** (2012): much bigger, ReLU, dropout, trained on graphics cards. It won ImageNet by a wide margin and started the deep learning boom.
- **VGG** (2014): only 3 by 3 convolutions, stacked deep.
- **Inception**, also called GoogLeNet (2014): several kernel sizes side by side in one module, with 1 by 1 layers to keep it cheap.
- **ResNet** (2015): skip connections, making 50 to 150 layers trainable.
- **DenseNet** (2017): every layer receives all earlier layers' outputs, joined.
- **MobileNet** (2017): depthwise separable convolutions, for phones.
- **EfficientNet** (2019): scale depth, width and image size together, by a fixed rule.

## The example we will use

The parameter counts of each design, computed from its list of layers.

## The equation, piece by piece

```
convolution: k * k * C_in * C_out + C_out
dense:       inputs * outputs + outputs
EfficientNet: depth * 1.2^phi, width * 1.1^phi, resolution * 1.15^phi
```

The EfficientNet numbers were chosen so that 1.2 times 1.1^2 times 1.15^2 is about 2: each step of phi roughly doubles the cost.

## The derivation

Why the dense layers dominate older designs: a dense layer's parameters grow with its input size times its output size. VGG's first dense layer takes 7 times 7 times 512 = 25088 inputs into 4096 outputs: over 100 million weights in one layer. Later designs replaced it with global average pooling.

## Walkthrough with numbers

### LeNet-5

For a 32 by 32 greyscale input: two 5 by 5 convolutions with 6 and 16 filters, then dense layers of 120, 84 and 10. Total: **61706**.

### AlexNet

In its single-tower form: five convolutions with 96, 256, 384, 384 and 256 filters, then dense layers of 4096, 4096 and 1000. Total: **62378344**, about 62 million.

### VGG-16

Thirteen 3 by 3 convolutions in five blocks, with 64, 128, 256, 512 and 512 channels, then three dense layers.

- Convolution part: **14714688**
- Whole network: **138357544**, about 138 million
- The first dense layer alone holds a share of **0.743** of everything.

### ResNet blocks

- A basic block, two 3 by 3 convolutions at 64 channels: **73856**
- A bottleneck block at 256 channels, 1 by 1 down to 64, 3 by 3, 1 by 1 back up: **70016**

The bottleneck works on four times the channels for slightly fewer parameters.

### Inception module 3a

From 192 channels: a 1 by 1 branch with 64, a 1 by 1 then 3 by 3 branch with 128, a 1 by 1 then 5 by 5 branch with 32, and a pooling branch with a 1 by 1 to 32. Parameters: **163696**. Output channels, joined: **256**.

### DenseNet

Starting with 64 channels and adding 32 per layer, after 4 layers the next layer receives **192** channels.

### MobileNet

A depthwise separable layer from 256 to 256: **67840** weights, against **589824** for a standard one: a share of **0.115**.

### EfficientNet

At phi = 1: depth times **1.2**, width times **1.1**, resolution times **1.15**, and the cost times about **1.92**.

## The code

```python
def conv(k, cin, cout):
    return k * k * cin * cout + cout


def dense(a, b):
    return a * b + b
```

In Keras, all of these are available ready-trained in `keras.applications`, for example `keras.applications.ResNet50(weights="imagenet")`. In PyTorch: `torchvision.models.resnet50(weights="IMAGENET1K_V2")`. Not run here.

## What the sighted picture shows

A timeline of network diagrams: a short chain for LeNet, a long straight chain for VGG, a chain with side-by-side branches for Inception, a chain with looping skip arrows for ResNet, and a chain where every box has arrows to every later box for DenseNet.

## When it goes wrong

- **Parameter count is not speed.** Inception and MobileNet are fast for their accuracy; VGG is slow despite simple layers.
- **Old designs as a default.** For most new work, a pretrained ResNet, EfficientNet or a newer design is a better start than VGG.
- **Input sizes.** Each pretrained network expects its own image size and scaling.

## The most important line

```python
vgg += conv(3, cin, c)
```

Even the largest networks are sums of the same small formula.

## Mental model to keep

### As a picture

The history of bridges. Each new design kept what worked and added one idea: longer spans, lighter materials, new supports. Skip connections were the suspension cables that let bridges become far longer.

### As a rule, without a picture

LeNet: the basic recipe. AlexNet: bigger, ReLU, dropout, GPUs. VGG: deep stacks of 3 by 3. Inception: parallel branches with 1 by 1 savings. ResNet: skips. DenseNet: join all earlier outputs. MobileNet: depthwise separable. EfficientNet: scale everything together.

## If you get confused, explore it by touch

Count the boxes in a list of layers on cards: two convolution cards for LeNet, thirteen for VGG. For a ResNet card, attach a string from its start to its end to show the skip.

## Check yourself

1. Parameters of a 3 by 3 convolution from 3 channels to 64?
2. Of two 3 by 3 convolutions at 128 channels?
3. What idea made networks of 100 layers trainable?

### Answers

1. 1792.
2. 295168.
3. Skip connections, from ResNet.

## Try next

- [Object detection](09-object-detection.md)
