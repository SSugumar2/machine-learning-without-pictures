# The graph language

- **Category**: Foundations
- **Prerequisites**: [The graph picture in your mind](02-the-graph-picture-in-your-mind.md)
- **Code file**: [03-the-graph-language.py](../code/00-foundations/03-the-graph-language.py)

## The idea in plain words

The previous file described graphs made of points and lines. Machine learning uses other kinds too: bars, boxes, coloured tables, rings and surfaces. Every one of them holds a list of numbers. This file says, for each kind, which list it holds, how we write it here, and what a sighted person notices in it.

One order is used for all of them: **what is being shown, then the numbers in a fixed order, then what stands out.**

## Bar graph

A bar graph compares groups. The x axis holds names, not numbers. Each name has an upright bar standing on the x axis, and the height of the bar is the number.

Example: rides made by one auto driver.

- Monday: 12
- Tuesday: 9
- Wednesday: 15
- Thursday: 9
- Friday: 18

There are 63 rides in all. What stands out: Friday is the highest. Tuesday and Thursday are equal and the lowest. A sighted person sees the Friday bar standing above the rest, and that Tuesday's bar is half its height.

There are gaps between the bars, because Monday and Tuesday are separate things. Nothing lies between them.

## Histogram

A histogram looks like a bar graph, but it answers a different question: **how are the values of one number spread out?** The x axis is cut into equal ranges, called bins. The height of each bar is how many values fall in that range.

Example: 20 passengers, and how many minutes each one waited.

- 0 to 5 minutes: 3 passengers
- 5 to 10 minutes: 8 passengers
- 10 to 15 minutes: 5 passengers
- 15 to 20 minutes: 3 passengers
- 20 to 25 minutes: 1 passenger

What stands out: the tallest bar is 5 to 10 minutes. From there the bars get lower and lower to the right. This long low side is called a **tail**, and because it is on the right we say the data is **skewed to the right**. Most people waited a short time, and a few waited long.

The bars touch each other, because the ranges follow each other with no gap. If you draw a smooth curve over the tops of the bars, you get a **density curve**. The bell is the most famous one.

## Box plot

A box plot shows a whole list with five numbers, plus the unusual values.

Example: nine buses, and how many minutes late each one was: 2, 4, 4, 5, 6, 7, 8, 9, 20.

- **The middle line of the box** is the median, the middle value: 6. Half the buses were later than this and half were earlier.
- **The lower edge of the box** is the first quartile: 4. A quarter of the values are at or below it.
- **The upper edge of the box** is the third quartile: 8. Three quarters of the values are at or below it.
- **The length of the box** is 8 minus 4 = 4. It is called the interquartile range, IQR. It holds the middle half of the buses.
- **The limits** for normal values are 1.5 box lengths beyond each edge: 4 - 6 = -2, and 8 + 6 = 14.
- **The whiskers** are thin lines from the box to the furthest normal values: 2 at the bottom and 9 at the top.
- **The separate dot** is 20. It is beyond 14, so it is marked as an outlier.

When the box is drawn upright, low values are at the bottom. What a sighted person notices: where the box sits, how long it is, whether the median is in its middle, and whether any dots are far away.

## Scatter plot

A scatter plot shows two numbers for each item, as separate points. We give the points as coordinates when there are few of them. When there are many, we give five things:

1. The number of points.
2. The smallest and largest x, and the smallest and largest y.
3. Which way the group leans: upward, downward, or no lean.
4. How tightly the points keep to that lean.
5. Any points that stand far from the rest, and any separate groups.

## Line graph with two lines

Often two lines share one graph, for example the cost on the training data and the cost on new data. We give both values at each x, then the gap, as we did with the two autos in linear regression. What matters is nearly always the gap: does it stay the same, grow, shrink, or change sign? When the gap changes sign, the lines have **crossed**.

## Heat map

A heat map is a table of numbers where every cell is painted. A light colour means a small number and a dark colour means a large one, or the other way round. The colour only saves a sighted reader from reading the numbers.

So we give the table itself, one row at a time. Then we say where the large values are: in one row, in one corner, or along the **diagonal**, which is the line of cells (1, 1), (2, 2), (3, 3) and so on.

## Three-dimensional surface

Sometimes one output depends on two inputs. For example, the cost depends on both m and c. Now each pair of inputs has its own height.

Think of a floor with positions on it, and a height above each position. All the heights together form a surface, like a cloth spread over uneven ground.

We describe it as a table. The columns are x, the rows are y, and the number in the cell is the height. Here is the surface where the height is x times x plus y times y.

How to read this table: the first column gives y, and the other columns give the height for x = -1, 0 and 1. For example, the first row says: when y is 1, the heights are 2, 1 and 2.

| y | x = -1 | x = 0 | x = 1 |
|---|---|---|---|
| 1 | 2 | 1 | 2 |
| 0 | 1 | 0 | 1 |
| -1 | 2 | 1 | 2 |

The lowest height, 0, is in the middle, and the heights grow in every direction. This is a **bowl**. It is the valley from the previous file, with a second direction added.

## Contour map

A contour map is the same surface seen from directly above. Lines join the places that have the same height, as on a map of hills.

For our bowl, the lines are circles around the origin, one inside the other.

- The places with height 1 form a circle that passes through (1, 0).
- Height 4: a circle through (2, 0).
- Height 9: a circle through (3, 0).

Walking along one of these lines, you stay at the same height. Crossing from one line to the next, you go up or down.

- **Round rings** mean the bowl is equally steep on all sides.
- **Long, narrow rings** mean it is steep in one direction and gentle in the other.
- When each ring stands for the same extra height, **rings close together** mean steep ground, and **rings far apart** mean gentle ground.

## Log scale

On an ordinary axis, equal distances mean equal **additions**: 0, 100, 200, 300. On a log scale, equal distances mean equal **multiplications**: 1, 10, 100, 1000.

It is used when numbers differ hugely. Suppose the cost during training goes 1000, 100, 10, 1. On an ordinary y axis this drops like a cliff, and then 10 and 1 look the same. On a log scale, every step is one equal move down, so the points make a straight line.

When you meet a log scale, ask "how many times larger?" and not "how much larger?".

## Mental model to keep

### As a picture

Every graph is a set of objects on a shelf or on a floor. Bars are stacks of coins in a row. A box plot is a rope with a box tied around its middle half. A surface is a cloth over uneven ground, and a contour map is the same cloth with a thread laid along each height.

### As a rule, without a picture

- Bar graph: a list of names with one number each.
- Histogram: a list of ranges with a count each.
- Box plot: five numbers and a list of outliers.
- Scatter plot: a list of pairs.
- Heat map and surface: a table of numbers.
- Contour map: for each height, the list of places that have it.

## Check yourself

1. A histogram of marks has its tall bars on the right and a long low side on the left. Is it skewed to the left or to the right?
2. In a box plot the box goes from 10 to 20. Is the value 40 an outlier?
3. On a contour map you move along one line. Does the height change?

### Answers

1. To the left. The skew is named after the side with the tail.
2. Yes. The box length is 10, so the upper limit is 20 + 15 = 35, and 40 is beyond it.
3. No. Every place on one contour line has the same height.

## Try next

- [Reading equations](04-reading-equations.md)
- [Describing data with numbers](14-describing-data-with-numbers.md), where the quartiles are calculated
