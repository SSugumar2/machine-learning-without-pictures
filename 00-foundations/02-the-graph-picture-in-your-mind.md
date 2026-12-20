# The graph picture in your mind

- **Category**: Foundations
- **Read this before**: any walkthrough that has a graph
- **Code file**: [02-the-graph-picture-in-your-mind.py](../code/00-foundations/02-the-graph-picture-in-your-mind.py), which checks every number here

## The idea in plain words

A graph shows how two numbers go together. One number is called x, the other is called y. Every pair of numbers becomes one point, and all the points together make a shape.

This file describes the graph itself: what it is made of, where everything sits, and what the common shapes are like. The walkthroughs do not repeat this. They only give coordinates, and you place them in the picture you build here.

## What a graph looks like

Think of a blank square page, standing upright in front of you, like a page on a notice board.

Two straight lines are drawn on it.

- **The x axis** is a level line. It runs from the left edge of the page to the right edge, halfway up.
- **The y axis** is an upright line. It runs from the bottom edge of the page to the top edge, halfway across.

The two lines cross in the exact middle of the page. Together they make a large **plus sign** that reaches all four edges.

**The origin** is the place where they cross. At the origin, x is 0 and y is 0, so its coordinates are (0, 0). Everything on a graph is measured from the origin.

The axes cut the page into four equal rooms: top right, top left, bottom left and bottom right. These rooms are the **four quadrants**. We come back to them soon.

### An example you can touch

Fold a square sheet of paper in half, open it, fold it in half the other way, and open it again. The two creases are the two axes. The place where they cross is the origin. The four parts of the sheet are the four quadrants. This is only to feel the layout once. After that, coordinates are enough.

## The numbers on the axes

Each axis is like a ruler with 0 in the middle.

**Along the x axis:**

- At the origin, x is 0.
- To the right of the origin, x is positive: 1, 2, 3, and so on. The further right, the larger x is.
- To the left of the origin, x is negative: -1, -2, -3, and so on. The further left, the smaller x is.

**Along the y axis:**

- At the origin, y is 0.
- Above the origin, y is positive: 1, 2, 3, and so on. The higher, the larger y is.
- Below the origin, y is negative: -1, -2, -3, and so on. The lower, the smaller y is.

### Scale

The marks on an axis are equally spaced, but one mark does not have to mean 1. It can mean 15 rupees, or 1000 people, or 0.1. What one mark stands for is called the **scale**.

The two axes can have different scales, because they often measure different things. On a graph of auto fares, the x axis can go up in single km while the y axis goes up in steps of 15 rupees.

## Coordinates

Every point has two numbers, written **(x, y)**. The first is always x. The second is always y.

- (3, 2) means x is 3 and y is 2. The point is right of the y axis and above the x axis.
- (2, 3) is a different point. It is less far to the right, and higher up.

So the order matters. The first number says how far right or left the point is. The second says how far up or down.

## The four quadrants

The quadrants are numbered 1 to 4. The count begins at the top right and goes round **anticlockwise**: top right, top left, bottom left, bottom right.

### Quadrant 1: top right

- x is positive and y is positive.
- Example: (3, 2).
- **We are here when** both numbers are above zero. Most real measurements live here, because km, rupees, age and height are not negative.

### Quadrant 2: top left

- x is negative and y is positive.
- Example: (-3, 2).
- **We are here when** the input is below zero but the output is above zero. For example, a temperature of minus 3 degrees, with 2 heaters sold.

### Quadrant 3: bottom left

- x is negative and y is negative.
- Example: (-3, -2).
- **We are here when** both numbers are below zero. For example, a student whose attendance is 3 days below average, and whose marks are 2 below average.

### Quadrant 4: bottom right

- x is positive and y is negative.
- Example: (3, -2).
- **We are here when** the input is above zero but the output is below zero. For example, 3 months after opening, a shop has a loss of 2 thousand rupees.

### How to tell the quadrant from the signs

You never need to picture it. Look only at the two signs.

- positive, positive: quadrant 1
- negative, positive: quadrant 2
- negative, negative: quadrant 3
- positive, negative: quadrant 4

### Points that are in no quadrant

If one of the numbers is 0, the point sits on an axis, not inside a quadrant.

- **y is 0:** the point is on the x axis. (4, 0) is on its right part, and (-4, 0) is on its left part.
- **x is 0:** the point is on the y axis. (0, 5) is on its upper part, and (0, -5) is on its lower part.
- **Both are 0:** the point is the origin.

## How a line moves from one quadrant to another

A line changes quadrant only by crossing an axis. When it crosses the x axis, y is 0 and the sign of y changes. When it crosses the y axis, x is 0 and the sign of x changes.

### A line that rises: y = 15x + 30

We read it from left to right, as x grows.

1. **(-3, -15).** Both are negative: quadrant 3.
2. **(-2, 0).** y is 0: the line crosses the x axis here.
3. **(-1, 15).** x is negative and y is positive: quadrant 2.
4. **(0, 30).** x is 0: the line crosses the y axis here.
5. **(1, 45).** Both are positive: quadrant 1. The line keeps rising and stays in this quadrant.

So this line comes from the bottom left, passes through the top left, and leaves through the top right. It never enters quadrant 4.

### A line that falls: y = -5x + 30

1. **(-1, 35).** Quadrant 2.
2. **(0, 30).** The line crosses the y axis.
3. **(1, 25).** Quadrant 1.
4. **(6, 0).** The line crosses the x axis.
5. **(7, -5).** x is positive and y is negative: quadrant 4.

So this line comes from the top left, passes through the top right, and leaves through the bottom right. It never enters quadrant 3.

## Common shapes

These shapes return again and again in machine learning. Each is described by its points, its movement from left to right, and what it resembles.

### Straight line

Equal changes in x always give equal changes in y. The slant never changes. It is like a ramp or a handrail. A rising line goes up from left to right. A falling line goes down. A flat line is level, like a shelf.

**You will meet it in:** linear regression.

### Valley

Points of y = x times x: (-2, 4), (-1, 1), (0, 0), (1, 1), (2, 4).

From the left, it falls steeply, then gently, is level at the bottom, then rises gently, then steeply. Both sides match. It is like a bowl cut in half. This one touches the origin at its lowest point. Its left side is in quadrant 2 and its right side is in quadrant 1.

**You will meet it in:** cost functions. The lowest point is the best answer.

### Bell

Points of the normal curve: (-2, 0.05), (-1, 0.24), (0, 0.40), (1, 0.24), (2, 0.05).

From the left, it starts almost level, just above the x axis. It rises to one rounded top above the origin, and comes down the same way on the right. It is like a temple bell, or a smooth heap of rice. It gets very close to the x axis at both ends but never touches it.

**You will meet it in:** probability and statistics.

### S shape, above the x axis

Points of the sigmoid: (-4, 0.02), (-2, 0.12), (0, 0.5), (2, 0.88), (4, 0.98).

On the far left it is almost level, just above 0. In the middle it climbs. On the far right it is almost level again, just below 1. It is like a path that is flat, climbs a slope, and is flat again at the top. It crosses the y axis at 0.5. It uses only quadrants 2 and 1, because y is never negative.

**You will meet it in:** logistic regression and neural networks.

### S shape, through the origin

Points of tanh: (-2, -0.96), (-1, -0.76), (0, 0), (1, 0.76), (2, 0.96).

It has the same flat, climb, flat movement, but it goes from just above -1 to just below 1. It passes through the origin, from quadrant 3 straight into quadrant 1.

**You will meet it in:** recurrent neural networks.

### Flat, then rising

Points of ReLU: (-2, 0), (-1, 0), (0, 0), (1, 1), (2, 2).

For every negative x, it lies exactly on the x axis. At the origin it bends sharply, and from there it is a straight rising line in quadrant 1. It is like a level floor that meets a ramp.

**You will meet it in:** most deep networks.

### Falling curve that levels off

Points: (0, 1), (1, 0.37), (2, 0.14), (3, 0.05).

It drops quickly at first, then more and more slowly, and comes close to the x axis without touching it. It is like a slide that is steep at the top and almost level at the end.

**You will meet it in:** the cost going down during training.

### Rising curve that keeps getting steeper

Points: (0, 1), (1, 2), (2, 4), (3, 8), (4, 16).

Each time x grows by 1, y doubles. It starts gently and soon climbs almost straight up.

**You will meet it in:** exponential growth and exploding gradients.

### Scattered points

Here nothing is joined. There are only separate points, like grains of rice dropped on a page. We ask which way the whole group leans.

- If larger x usually comes with larger y, the group leans upward from bottom left to top right.
- If larger x usually comes with smaller y, it leans downward from top left to bottom right.
- If there is no pattern, the group has no lean at all.

**You will meet it in:** real data, before any model is fitted.

## How every walkthrough describes a graph

Each graph is given in the same order, so you always know what comes next.

1. What x measures, and what y measures.
2. The coordinates of the important points, from left to right.
3. What each important point means.
4. The whole shape, in one sentence.

## Mental model to keep

### As a picture

A plus sign that fills a page, with four rooms around it. The middle of the plus sign is (0, 0). Right and up are positive. Left and down are negative. A point is in one of the rooms, or on one of the lines.

### As a rule, without a picture

A graph is a list of pairs (x, y), in order of x. The signs of the two numbers give the quadrant. To know the shape, look at how y changes each time x grows by 1: the same change means a straight line, a growing or shrinking change means a curve, and a change that turns from falling to rising means the bottom of a valley.

## Check yourself

1. Which quadrant is (-4, 6) in? And (5, -1)?
2. Where is (0, -3)?
3. For y = 2x - 4, the points are (0, -4), (1, -2), (2, 0) and (3, 2). Where does the line cross each axis? Which quadrants are (1, -2) and (3, 2) in?
4. In a list of points, y goes 9, 4, 1, 0, 1, 4, 9. What shape is it?

### Answers

1. (-4, 6) is in quadrant 2. (5, -1) is in quadrant 4.
2. On the y axis, below the origin. It is in no quadrant.
3. It crosses the y axis at (0, -4) and the x axis at (2, 0). (1, -2) is in quadrant 4, and (3, 2) is in quadrant 1.
4. A valley. y falls, reaches its lowest value, and rises again.

## Try next

- [Simple linear regression](../06-regression-models/01-simple-linear-regression.md): a straight line and a valley, both used for real work
