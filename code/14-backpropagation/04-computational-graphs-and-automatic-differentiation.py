# Checks every number in 14-backpropagation/04-computational-graphs-and-automatic-differentiation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


class Value:
    """A number that remembers how it was made, so it can send gradients back."""

    def __init__(self, data, parents=(), op=""):
        self.data, self.grad, self.parents, self.op = data, 0.0, parents, op
        self.back = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def back():
            self.grad += out.grad
            other.grad += out.grad
        out.back = back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def back():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.back = back
        return out

    def sin(self):
        out = Value(math.sin(self.data), (self,), "sin")

        def back():
            self.grad += math.cos(self.data) * out.grad
        out.back = back
        return out

    def backward(self):
        order, seen = [], set()

        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v.back()


# f(x, y) = x * y + sin(x), at x = 2, y = 3
x, y = Value(2.0), Value(3.0)
a = x * y
b = x.sin()
f = a + b
check("forward: a = x y, b = sin x, f", [a.data, r(b.data, 4), r(f.data, 4)],[6, 0.9093, 6.9093])
f.backward()
check("reverse mode: df/dx, df/dy", [r(x.grad, 4), r(y.grad, 4)],[2.5839, 2])
check("by hand: y + cos x, and x", [r(3 + math.cos(2), 4), 2.0],[2.5839, 2])
check("nudge test", [r(nudge(lambda v: v * 3 + math.sin(v), 2), 4), r(nudge(lambda v: 2 * v + math.sin(2), 3), 4)],[2.5839, 2])


class Dual:
    """Forward mode: carry a value and its slope together."""

    def __init__(self, v, d):
        self.v, self.d = v, d

    def __add__(self, o):
        return Dual(self.v + o.v, self.d + o.d)

    def __mul__(self, o):
        return Dual(self.v * o.v, self.d * o.v + self.v * o.d)


def dsin(u):
    return Dual(math.sin(u.v), math.cos(u.v) * u.d)


fx = Dual(2, 1) * Dual(3, 0) + dsin(Dual(2, 1))
fy = Dual(2, 0) * Dual(3, 1) + dsin(Dual(2, 0))
check("forward mode: df/dx (seed x), df/dy (seed y)", [r(fx.d, 4), r(fy.d, 4)],[2.5839, 2])

check("check yourself", [r(4 * 1 + 1 * 4, 1)],8)

finish()
