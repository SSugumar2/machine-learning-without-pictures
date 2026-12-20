# Checks every number in 16-convolutional-networks/08-well-known-cnn-designs.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def conv(k, cin, cout):
    return k * k * cin * cout + cout


def dense(a, b):
    return a * b + b


lenet = conv(5, 1, 6) + conv(5, 6, 16) + dense(400, 120) + dense(120, 84) + dense(84, 10)
check("LeNet-5 (32 by 32 grey input)", lenet,61706)
vgg_cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
cin, vgg = 3, 0
for c in vgg_cfg:
    if c != "M":
        vgg += conv(3, cin, c)
        cin = c
conv_part = vgg
vgg += dense(7 * 7 * 512, 4096) + dense(4096, 4096) + dense(4096, 1000)
check("VGG-16: convolution part, whole network", [conv_part, vgg],[14714688, 138357544])
check("share of VGG-16 in its first dense layer", r(dense(7 * 7 * 512, 4096) / vgg, 3),0.743)
alex = conv(11, 3, 96) + conv(5, 96, 256) + conv(3, 256, 384) + conv(3, 384, 384) + conv(3, 384, 256) + dense(6 * 6 * 256, 4096) + dense(4096, 4096) + dense(4096, 1000)
check("AlexNet, single-tower version", alex,62378344)
basic = 2 * conv(3, 64, 64)
bottleneck = conv(1, 256, 64) + conv(3, 64, 64) + conv(1, 64, 256)
check("ResNet basic block 64 channels, bottleneck block 256 channels (biases kept)", [basic, bottleneck],[73856, 70016])
incep = conv(1, 192, 64) + conv(1, 192, 96) + conv(3, 96, 128) + conv(1, 192, 16) + conv(5, 16, 32) + conv(1, 192, 32)
check("Inception module 3a: parameters, output channels", [incep, 64 + 128 + 32 + 32],[163696, 256])
check("DenseNet: channels after 4 layers, start 64, growth 32", 64 + 4 * 32,192)
mob = 3 * 3 * 256 + 256 * 256
check("MobileNet depthwise separable against standard, 256 to 256", [mob, 3 * 3 * 256 * 256, r(mob / (3 * 3 * 256 * 256), 3)],[67840, 589824, 0.115])
phi = 1
check("EfficientNet scaling at phi 1: depth, width, resolution, cost", [1.2 ** phi, 1.1 ** phi, 1.15 ** phi, r(1.2 * 1.1 ** 2 * 1.15 ** 2, 3)],[1.2, 1.1, 1.15, 1.92])
check("check yourself", [conv(3, 3, 64), 2 * conv(3, 128, 128)],[1792, 295168])

finish()
