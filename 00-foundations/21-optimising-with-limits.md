# Optimising with limits

- **Category**: Foundations
- **Prerequisites**: [Partial derivatives and gradients](09-partial-derivatives-and-gradients.md), [The shape of a cost surface](20-the-shape-of-a-cost-surface.md)
- **Code file**: [21-optimising-with-limits.py](../code/00-foundations/21-optimising-with-limits.py)

## The idea in plain words

Sometimes you cannot go to the lowest point, because a rule stops you. "Find the best plan, but do not spend more than 1000 rupees."

The method of **Lagrange multipliers** turns such a problem with a rule into an ordinary one without a rule. Support vector machines, principal component analysis and ridge regression are all explained with it.

You can skip this file on the first reading, and come back when you reach support vector machines.

## An exact rule: the fence

You have 20 metres of fence for a rectangular garden. Length plus width must be 10. Which shape has the largest area?

- 1 by 9: area 9
- 2 by 8: 16
- 3 by 7: 21
- 4 by 6: 24
- 5 by 5: **25**
- 6 by 4: 24
- 7 by 3: 21

The best is the square, **5 by 5**.

Written as a problem: make `f = x*y` as large as possible, with the rule `x + y = 10`.

## What is special at the best place?

Look at the two gradients.

- The gradient of the area, x times y, is (y, x).
- The gradient of the rule, x + y, is (1, 1).

At 2 by 8 the gradient of the area is (8, 2). It points mostly along x: one more metre of length would help much more than one more metre of width. So exchange width for length. You are allowed to, because the total stays 10.

At 5 by 5 the gradient of the area is (5, 5). Both directions help equally, so an exchange gains nothing. You are finished.

And (5, 5) is 5 times (1, 1). **At the best place, the gradient of the goal is a multiple of the gradient of the rule.** This is the whole method.

## The Lagrange multiplier

That multiple is called lambda. Here lambda = **5**.

```
gradient of f = lambda * gradient of the rule
```

It is usually packed into one function, the **Lagrangian**:

```
L(x, y, lambda) = x*y - lambda * (x + y - 10)
```

**Read aloud:** "L equals x times y, minus lambda times the rule, x plus y minus 10."

Set all three derivatives to 0, and you get everything that you need.

### What lambda tells you

Lambda is the **price of the rule**: how much the best result improves if the limit is loosened by 1.

Loosen it from 10 to 11. The best garden is now 5.5 by 5.5, with area 30.25. The gain is 5.25, close to 5. For a tiny change of the limit, the gain is exactly 5 for each unit.

## A rule with "at most"

Many rules are not exact: spend **at most** 1000 rupees. Such a rule may or may not matter.

Make `(x - 5)^2` as small as possible. Without a rule, the answer is x = 5.

### Case 1: the rule stops you. x is at most 3

- x = 1: 16
- x = 2: 9
- x = 3: **4**, the best that is allowed

You would like to go to 5, but the wall is at 3. So you stand **at the wall**. The rule is **active**. Its price, called mu, is **4**: if the wall moves by a tiny bit, the cost falls 4 times as much.

### Case 2: the rule does not matter. x is at most 7

The best place, x = 5, is allowed. The wall is far away, and nobody pushes against it. The rule is **inactive**, and its price is **0**.

### The KKT conditions

The names are Karush, Kuhn and Tucker. Their conditions only write down these two cases.

1. **Balance:** the gradient of the cost plus mu times the gradient of the rule is 0.
2. **Allowed:** the rule is kept.
3. **No negative price:** mu is 0 or larger. A wall can push you back, but it cannot pull you.
4. **Either the wall or the price is zero:** mu times the distance to the wall is 0. If you are not at the wall, the price is 0. If the price is not 0, you are at the wall.

The fourth one is called complementary slackness. In a support vector machine whose street has no points inside it, this has a useful meaning: only the points that touch the edge of the street have a price above 0. These are the support vectors. All other points could be removed, and nothing would change.

## The derivation

Find the point on the line x + y = 4 that is closest to the origin. So make `x^2 + y^2` as small as possible.

1. The Lagrangian: `L = x^2 + y^2 - lambda*(x + y - 4)`.
2. Derivative for x: `2x - lambda = 0`, so `x = lambda/2`.
3. Derivative for y: `2y - lambda = 0`, so `y = lambda/2`.
4. Therefore x = y.
5. Derivative for lambda: `x + y - 4 = 0`. It simply gives back the rule.
6. With x = y: `2x = 4`, so **x = 2 and y = 2**, and lambda = 4.

Check by trying: x = 0, 1, 2, 3, 4 gives 16, 10, **8**, 10, 16. The smallest is at x = 2.

### Why must the two gradients line up?

1. Suppose you stand at a place that keeps the rule, and you take a tiny step that still keeps it. Such a step is at a right angle to the gradient of the rule, because along it the rule does not change.
2. If the gradient of f has any part along this step, you can improve f by going one way or the other. So you are not yet at the best place.
3. At the best place, therefore, the gradient of f has no part along the allowed steps.
4. Then it also is at a right angle to them, so it points along the same line as the gradient of the rule.

## The link to regularisation

"Make the cost small, but keep the weights within a limit" is a problem with a wall. The Lagrangian turns it into "make the cost, **plus a price times the size of the weights**, small". That is ridge regression. The strength of the penalty is the Lagrange multiplier.

In Case 1 above, the new function without a wall is `(x - 5)^2 + 4*(x - 3)`. It gives 5, **4** and 5 for x = 2, 3 and 4. Its lowest point is at x = 3 all by itself. The price has replaced the wall.

## What the sighted picture shows

The contour lines of f, and the rule drawn as one line across them. At most places the rule line cuts through the contour lines. At the best place it only touches one of them, without crossing it. "Touching without crossing" is the picture of two gradients that line up.

## Mental model to keep

### As a picture

You are holding a dog's lead while the dog pulls towards a tree. If the lead is too short, the dog stands at full length with the lead tight, as near to the tree as it can be. How hard it pulls is the multiplier. If the lead is long enough, the dog sits at the tree, the lead is loose, and the pull is 0.

### As a rule, without a picture

1. Write goal minus lambda times rule.
2. Set every derivative to 0, including the one for lambda.
3. Lambda is the price of the rule.
4. For "at most" rules: either you are at the limit, or the price is 0.

## Check yourself

1. Length plus width must be 6. What is the largest area?
2. A budget rule has a multiplier of 0. Would a larger budget help?
3. Which points of a support vector machine have a multiplier above 0?

### Answers

1. 3 by 3, with area 9.
2. No. The rule is not stopping you.
3. Only those that touch the edge of the street, or lie inside it. They are the support vectors.

## Try next

- [Simple linear regression](../06-regression-models/01-simple-linear-regression.md)
- [Loss, cost and objective](../03-loss-and-cost-functions/01-loss-cost-and-objective.md)
