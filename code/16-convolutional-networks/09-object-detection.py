# Checks every number in 16-convolutional-networks/09-object-detection.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def iou(a, b):
    """Boxes as (x1, y1, x2, y2)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return inter / (area(a) + area(b) - inter)


A, B = (0, 0, 4, 4), (2, 2, 6, 6)
check("overlap area, union, IoU", [4, 16 + 16 - 4, r(iou(A, B), 4)],[4, 28, 0.1429])
check("IoU: same box, inside, apart", [iou(A, A), r(iou(A, (1, 1, 3, 3)), 4), iou(A, (5, 5, 6, 6))],[1, 0.25, 0])
BOXES = [((10, 10, 50, 50), 0.9), ((12, 12, 52, 52), 0.8), ((60, 60, 90, 90), 0.75), ((15, 8, 48, 47), 0.6)]


def nms(boxes, limit):
    keep = []
    for b, s in sorted(boxes, key=lambda t: -t[1]):
        if all(iou(b, k) < limit for k, _ in keep):
            keep.append((b, s))
    return keep


check("IoU of box 1 with boxes 2, 3, 4", [r(iou(BOXES[0][0], b), 3) for b, s in BOXES[1:]],[0.822, 0, 0.733])
check("kept by NMS at 0.5: their scores", [s for b, s in nms(BOXES, 0.5)],[0.9, 0.75])
# box encoding relative to an anchor (centre x, centre y, width, height)
anchor = (32, 32, 20, 40)
truth = (36, 30, 25, 30)
code = [(truth[0] - anchor[0]) / anchor[2], (truth[1] - anchor[1]) / anchor[3], math.log(truth[2] / anchor[2]), math.log(truth[3] / anchor[3])]
check("offsets to learn: dx, dy, dw, dh", [r(v, 4) for v in code],[0.2, -0.05, 0.2231, -0.2877])
back = (anchor[0] + code[0] * anchor[2], anchor[1] + code[1] * anchor[3], anchor[2] * math.exp(code[2]), anchor[3] * math.exp(code[3]))
check("decoded back", [r(v, 4) for v in back],[36, 30, 25, 30])
check("YOLO grid 7 by 7 on 448: cell of centre (300, 100), counted from 0", [int(100 // 64), int(300 // 64)],[1, 4])
check("YOLO v1 output numbers: 7 * 7 * (2 * 5 + 20)", 7 * 7 * (2 * 5 + 20),1470)
check("check yourself", [r(iou((0, 0, 2, 2), (1, 0, 3, 2)), 3)],0.333)

finish()
